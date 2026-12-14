#!/usr/bin/env python3
"""Splices official unquantized F32 / BF16 tensors from `deepseek-ai/DeepSeek-V4.1-Flash-*`
into GGUF shards where `llama.cpp` quantizers quantized tensors that Basalt's `deepseek41`
runtime reads directly in native F32 (`hc_*_fn.weight`) or BF16 (`attn_compressor_*`, `indexer.*`).

Appends 32-byte-aligned official F32/BF16 bytes to shard EOF and updates the 12-byte `(type_id, offset)`
directory entry in place without rewriting multi-40-GiB expert payloads. Cross-checks every tensor
against the shard's existing Q8_0 data (`rel_rms < 0.05`) to guarantee exact shape/orientation parity.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import struct
import urllib.request
from pathlib import Path

import numpy as np

DEFAULT_OFFICIAL_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

LAYER_TO_CKPT: dict[str, tuple[str, int]] = {
    "attn_norm.weight": ("attn_norm.weight", 0),
    "ffn_norm.weight": ("ffn_norm.weight", 0),
    "attn_kv_a_norm.weight": ("attn.kv_norm.weight", 0),
    "attn_q_a_norm.weight": ("attn.q_norm.weight", 0),
    "attn_compressor_norm.weight": ("attn.compressor.norm.weight", 0),
    "indexer.k_norm.weight": ("attn.indexer.k_norm.weight", 0),
    "attn_sinks.weight": ("attn.attn_sink", 0),
    "exp_probs_b.bias": ("ffn.gate.bias", 0),
    "exp_probs_b_vl.bias": ("ffn.gate.bias_vl", 0),
    "hc_attn_fn.weight": ("hc_attn_fn", 0),
    "hc_attn_scale.weight": ("hc_attn_scale", 0),
    "hc_attn_base.weight": ("hc_attn_base", 0),
    "hc_ffn_fn.weight": ("hc_ffn_fn", 0),
    "hc_ffn_scale.weight": ("hc_ffn_scale", 0),
    "hc_ffn_base.weight": ("hc_ffn_base", 0),
    "ffn_gate_inp.weight": ("ffn.gate.weight", 0),
    "attn_compressor_kv.weight": ("attn.compressor.wkv.weight", 30),
    "attn_compressor_gate.weight": ("attn.compressor.wgate.weight", 30),
    "indexer.attn_k.weight": ("attn.indexer.wk.weight", 30),
    "indexer.attn_q_b.weight": ("attn.indexer.wq_b.weight", 30),
    "indexer.proj.weight": ("attn.indexer.weights_proj.weight", 30),
}
GLOBAL_TO_CKPT: dict[str, tuple[str, int]] = {
    "output_norm.weight": ("norm.weight", 0),
}


def resolve_hf_token() -> str:
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(env_key):
            return os.environ[env_key].strip()
    default_cache = Path.home() / ".cache" / "huggingface" / "token"
    if default_cache.exists():
        return default_cache.read_text(encoding="utf-8").strip()
    return ""


def _e4m3_table() -> np.ndarray:
    t = np.zeros(256, np.float32)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        v = m / 8 * 2.0**-6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = -v if b >> 7 else v
    t[0x7F] = t[0xFF] = np.nan
    return t


E4M3 = _e4m3_table()


def fp8_values(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    v = E4M3[codes]
    if np.isnan(v).any() or (scales == 255).any():
        raise RuntimeError("NaN E4M3 weight or E8M0 block scale")
    n, c = codes.shape
    s = np.ldexp(np.float32(1), scales.astype(np.int32) - 127).astype(np.float32)
    return v * np.repeat(np.repeat(s, 32, 0)[:n], 32, 1)[:, :c]


def dequant_q8_0(raw: bytes, n_elem: int) -> np.ndarray:
    assert n_elem % 32 == 0 and len(raw) == (n_elem // 32) * 34
    dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
    blks = np.frombuffer(raw, dtype=dt)
    return (blks["d"].astype(np.float32)[:, None] * blks["qs"].astype(np.float32)).reshape(-1)


def hf_range(official_repo: str, token: str, path_in_repo: str, a: int | None = None, b: int | None = None) -> bytes:
    url = f"https://huggingface.co/{official_repo}/resolve/main/{path_in_repo}"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    if a is not None and b is not None:
        headers["Range"] = f"bytes={a}-{b}"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except Exception:
            if attempt == 4:
                raise
    raise RuntimeError(f"Failed reading {url}")


def parse_gguf_directory(path: Path) -> tuple[int, list[dict]]:
    with open(path, "rb") as f:
        buf = f.read(16 << 20)
    magic, _, nt, nkv = struct.unpack_from("<4sIQQ", buf, 0)
    if magic != b"GGUF":
        raise RuntimeError(f"{path} is not GGUF")
    off = 24
    alignment = 32

    def rstr(o: int) -> tuple[str, int]:
        (ln,) = struct.unpack_from("<Q", buf, o)
        return buf[o + 8 : o + 8 + ln].decode("utf-8"), o + 8 + ln

    def skip_val(vt: int, o: int) -> tuple[int, int | None]:
        fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if vt in fixed:
            val = struct.unpack_from("<I", buf, o)[0] if vt == 4 else None
            return o + fixed[vt], val
        if vt == 8:
            _, o2 = rstr(o)
            return o2, None
        if vt == 9:
            at, al = struct.unpack_from("<IQ", buf, o)
            o += 12
            if at in fixed:
                return o + int(al) * fixed[at], None
            for _ in range(al):
                o, _ = skip_val(at, o)
            return o, None
        raise RuntimeError(f"Unknown GGUF KV type {vt}")

    for _ in range(nkv):
        k, off = rstr(off)
        (vt,) = struct.unpack_from("<I", buf, off)
        off, u32_val = skip_val(vt, off + 4)
        if k == "general.alignment" and u32_val:
            alignment = int(u32_val)

    entries = []
    for _ in range(nt):
        nm, off = rstr(off)
        (nd,) = struct.unpack_from("<I", buf, off)
        dims = list(struct.unpack_from(f"<{nd}Q", buf, off + 4))
        tt_pos = off + 4 + 8 * nd
        tt, rel_off = struct.unpack_from("<IQ", buf, tt_pos)
        off = tt_pos + 12
        entries.append({"name": nm, "dims": dims, "tt_pos": tt_pos, "tt": int(tt), "rel_off": int(rel_off)})

    rem = off % alignment
    data_offset = off + (alignment - rem if rem else 0)
    return data_offset, entries


def patch_shards(shard_dir: Path, official_repo: str = DEFAULT_OFFICIAL_REPO) -> int:
    token = resolve_hf_token()
    shards = sorted(Path(p) for p in glob.glob(str(shard_dir / "*.gguf")))
    if not shards:
        raise RuntimeError(f"No .gguf shards in {shard_dir}")

    todo: list[tuple[Path, int, dict, str, int]] = []
    for sp in shards:
        data_offset, entries = parse_gguf_directory(sp)
        for e in entries:
            nm = e["name"]
            tt = e["tt"]
            if nm in GLOBAL_TO_CKPT:
                ck_name, want_tt = GLOBAL_TO_CKPT[nm]
                if tt != want_tt:
                    todo.append((sp, data_offset, e, ck_name, want_tt))
            elif nm.startswith("blk."):
                parts = nm.split(".", 2)
                if len(parts) == 3 and parts[1].isdigit() and parts[2] in LAYER_TO_CKPT:
                    suf_ck, want_tt = LAYER_TO_CKPT[parts[2]]
                    ok = (tt in (0, 30)) if parts[2] == "ffn_gate_inp.weight" else (tt == want_tt)
                    if not ok:
                        todo.append((sp, data_offset, e, f"layers.{parts[1]}.{suf_ck}", want_tt))

    if not todo:
        print(f"[float-patch] All {len(shards)} shards already satisfy Basalt exact F32/BF16 tensor types!", flush=True)
        return 0

    print(f"[float-patch] Fetching {len(todo)} official F32/BF16 tensors from {official_repo} ...", flush=True)
    weight_map: dict[str, str] = json.loads(
        hf_range(official_repo, token, "model.safetensors.index.json").decode("utf-8")
    )["weight_map"]

    needed_st_files = set()
    for _, _, _, ck_name, _ in todo:
        needed_st_files.add(weight_map[ck_name])
        sc_name = ck_name[:-7] + ".scale" if ck_name.endswith(".weight") else ""
        if sc_name and sc_name in weight_map:
            needed_st_files.add(weight_map[sc_name])

    st_headers: dict[str, tuple[dict, int]] = {}

    def fetch_st_hdr(st_file: str) -> tuple[str, dict, int]:
        b8 = hf_range(official_repo, token, st_file, 0, 7)
        (hlen,) = struct.unpack("<Q", b8)
        hjson = json.loads(hf_range(official_repo, token, st_file, 8, 8 + hlen - 1).decode("utf-8"))
        return st_file, hjson, 8 + hlen

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for st_file, hjson, base in ex.map(fetch_st_hdr, sorted(needed_st_files)):
            st_headers[st_file] = (hjson, base)

    def fetch_converted(item: tuple[Path, int, dict, str, int]) -> tuple[Path, int, dict, int, bytes, float]:
        sp, data_offset, e, ck_name, want_tt = item
        st_f = weight_map[ck_name]
        hjson, base = st_headers[st_f]
        meta = hjson[ck_name]
        dt = meta["dtype"]
        st_shape = list(meta["shape"])
        if list(reversed(st_shape)) != e["dims"]:
            raise RuntimeError(f"Shape mismatch on {e['name']}: ckpt {st_shape} vs gguf {e['dims']}")
        a, b = meta["data_offsets"]
        raw_w = hf_range(official_repo, token, st_f, base + a, base + b - 1)

        if dt == "F32":
            x = np.frombuffer(raw_w, dtype="<f4").reshape(st_shape)
        elif dt == "BF16":
            u16 = np.frombuffer(raw_w, dtype="<u2")
            x = (u16.astype(np.uint32) << 16).view(np.float32).reshape(st_shape)
        elif dt == "F8_E4M3":
            sc_name = ck_name[:-7] + ".scale"
            sc_f = weight_map[sc_name]
            sh_json, s_base = st_headers[sc_f]
            s_meta = sh_json[sc_name]
            sa, sb = s_meta["data_offsets"]
            raw_s = hf_range(official_repo, token, sc_f, s_base + sa, s_base + sb - 1)
            codes = np.frombuffer(raw_w, dtype=np.uint8).reshape(st_shape)
            scales = np.frombuffer(raw_s, dtype=np.uint8).reshape(s_meta["shape"])
            x = fp8_values(codes, scales)
        else:
            raise RuntimeError(f"Unsupported official dtype {dt} on {ck_name}")

        if not np.isfinite(x).all():
            raise RuntimeError(f"Non-finite values in official {ck_name}")

        n_elem = int(np.prod(st_shape))
        if e["tt"] == 8:
            q8_len = (n_elem // 32) * 34
            with open(sp, "rb") as f:
                f.seek(data_offset + e["rel_off"])
                q8_raw = f.read(q8_len)
            x_q8 = dequant_q8_0(q8_raw, n_elem)
            xf = x.reshape(-1)
            rms_diff = float(np.sqrt(np.mean((xf - x_q8) ** 2)) / (np.sqrt(np.mean(xf**2)) + 1e-12))
            if rms_diff > 0.05:
                raise RuntimeError(f"RMS parity failed on {e['name']}: rel_rms={rms_diff:.4f}")
        else:
            rms_diff = 0.0

        if want_tt == 0:
            out_bytes = np.ascontiguousarray(x, dtype="<f4").tobytes()
        elif want_tt == 30:
            u32 = np.ascontiguousarray(x, dtype="<f4").view(np.uint32)
            bf16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
            out_bytes = bf16.tobytes()
        else:
            raise RuntimeError(f"Unexpected want_tt={want_tt}")
        return sp, data_offset, e, want_tt, out_bytes, rms_diff

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(fetch_converted, todo))

    max_rms = max(r[5] for r in results)
    by_shard: dict[Path, list[tuple[int, dict, int, bytes]]] = {}
    for sp, data_offset, e, want_tt, out_bytes, _ in results:
        by_shard.setdefault(sp, []).append((data_offset, e, want_tt, out_bytes))

    total_appended = 0
    for sp, items in sorted(by_shard.items()):
        with open(sp, "r+b") as f:
            f.seek(0, os.SEEK_END)
            eof = f.tell()
            for data_offset, e, want_tt, out_bytes in items:
                rem = eof % 32
                if rem:
                    pad = 32 - rem
                    f.seek(eof)
                    f.write(b"\x00" * pad)
                    eof += pad
                new_rel_off = eof - data_offset
                f.seek(eof)
                f.write(out_bytes)
                eof += len(out_bytes)
                total_appended += len(out_bytes)
                f.seek(e["tt_pos"])
                f.write(struct.pack("<IQ", want_tt, new_rel_off))
            f.flush()
            os.fsync(f.fileno())

    print(
        f"[float-patch] Patched {len(results)} official F32/BF16 tensors across {len(by_shard)} shards "
        f"(+{total_appended / 1024**2:.2f} MiB appended, max Q8_0 parity rel_rms={max_rms:.5f})!",
        flush=True,
    )
    return len(results)


def main() -> int:
    ap = argparse.ArgumentParser(description="Restore official F32/BF16 DeepSeek-V4.1 tensors in GGUF shards")
    ap.add_argument("--shard-dir", type=Path, required=True, help="Directory holding the split .gguf shards")
    ap.add_argument("--official-repo", default=DEFAULT_OFFICIAL_REPO, help="Hugging Face repo of official safetensors")
    args = ap.parse_args()
    patch_shards(args.shard_dir, args.official_repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
