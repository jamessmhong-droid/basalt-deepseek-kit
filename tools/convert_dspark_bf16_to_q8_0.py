#!/usr/bin/env python3
"""Quantizes BF16 dense projections (`fc.weight`, `blk.*.attn_*`, `blk.*.ffn_*_shexp`)
in a DeepSeek-V4.1 `DSpark` drafter GGUF to `Q8_0` while preserving the raw GGUF KV metadata
header and all other tensors bit-for-bit, satisfying Basalt's `check_dspark` decode requirement.
"""

from __future__ import annotations

import argparse
import os
import re
import struct
from pathlib import Path

import gguf
import numpy as np


def convert_dspark_bf16_to_q8_0(src_gguf: Path, dst_gguf: Path) -> Path:
    with open(src_gguf, "rb") as f:
        head_buf = f.read(16 << 20)

    magic, _, n_tensors, n_kv = struct.unpack_from("<4sIQQ", head_buf, 0)
    if magic != b"GGUF":
        raise RuntimeError(f"Not a GGUF file: {src_gguf}")
    off = 24

    def rstr(o: int) -> tuple[bytes, str, int]:
        (ln,) = struct.unpack_from("<Q", head_buf, o)
        raw_s = head_buf[o + 8 : o + 8 + ln]
        return raw_s, raw_s.decode("utf-8", "replace"), o + 8 + ln

    def skip_val(t: int, o: int) -> int:
        m = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in m:
            return o + m[t]
        if t == 8:
            _, _, o = rstr(o)
            return o
        if t == 9:
            at, al = struct.unpack_from("<IQ", head_buf, o)
            o += 12
            for _ in range(al):
                o = skip_val(at, o)
            return o
        raise ValueError(f"Unknown GGUF KV type {t}")

    alignment = 32
    for _ in range(n_kv):
        _, kname, off = rstr(off)
        (vt,) = struct.unpack_from("<I", head_buf, off)
        off += 4
        if kname == "general.alignment" and vt == 4:
            (alignment,) = struct.unpack_from("<I", head_buf, off)
        off = skip_val(vt, off)
    kv_end = off

    t_entries = []
    for _ in range(n_tensors):
        raw_nm, nm, off = rstr(off)
        (nd,) = struct.unpack_from("<I", head_buf, off)
        dims = struct.unpack_from(f"<{nd}Q", head_buf, off + 4)
        off += 4 + 8 * nd
        tt, toff = struct.unpack_from("<IQ", head_buf, off)
        off += 12
        t_entries.append((raw_nm, nm, nd, dims, tt, toff))

    src_data_start = (off + alignment - 1) // alignment * alignment
    src_file_size = src_gguf.stat().st_size

    by_off = sorted(range(len(t_entries)), key=lambda i: t_entries[i][5])
    src_nbytes = [0] * len(t_entries)
    for rank, idx in enumerate(by_off):
        cur_off = t_entries[idx][5]
        nxt_off = t_entries[by_off[rank + 1]][5] if rank + 1 < len(by_off) else (src_file_size - src_data_start)
        src_nbytes[idx] = nxt_off - cur_off

    def align_up(x: int) -> int:
        return (x + alignment - 1) // alignment * alignment

    new_tt = []
    new_rel_off = []
    is_quant_target = []
    cur_new_rel = 0
    for idx, (_, nm, _, dims, tt, _) in enumerate(t_entries):
        n_elem = 1
        for d in dims:
            n_elem *= int(d)
        if tt == 30 and (nm == "fc.weight" or re.match(r"^blk\.\d+\.(attn_|ffn_.*_shexp)", nm)):
            if dims[0] % 32 != 0:
                raise RuntimeError(f"Cannot Q8_0 quantize {nm} with inner dim {dims[0]}")
            q_bytes = (n_elem // 32) * 34
            new_tt.append(8)
            is_quant_target.append((True, q_bytes))
            new_rel_off.append(cur_new_rel)
            cur_new_rel = align_up(cur_new_rel + q_bytes)
        else:
            raw_len = src_nbytes[idx]
            new_tt.append(tt)
            is_quant_target.append((False, raw_len))
            new_rel_off.append(cur_new_rel)
            cur_new_rel = align_up(cur_new_rel + raw_len)

    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = Path(str(dst_gguf) + ".tmp")
    n_conv = 0
    with open(src_gguf, "rb") as sf, open(tmp_dst, "wb") as df:
        df.write(head_buf[:kv_end])
        for idx, (raw_nm, _, nd, dims, _, _) in enumerate(t_entries):
            df.write(struct.pack("<Q", len(raw_nm)))
            df.write(raw_nm)
            df.write(struct.pack(f"<I{nd}QIQ", nd, *dims, new_tt[idx], new_rel_off[idx]))
        if df.tell() != off:
            raise RuntimeError(f"Header offset drift: {df.tell()} != {off}")
        pad0 = src_data_start - df.tell()
        if pad0 > 0:
            df.write(b"\x00" * pad0)

        for idx, (_, nm, _, dims, _, toff) in enumerate(t_entries):
            do_q8, expected_len = is_quant_target[idx]
            target_abs = src_data_start + new_rel_off[idx]
            if df.tell() < target_abs:
                df.write(b"\x00" * (target_abs - df.tell()))
            if df.tell() != target_abs:
                raise RuntimeError(f"Payload offset mismatch at {nm}: {df.tell()} != {target_abs}")
            sf.seek(src_data_start + toff)
            if do_q8:
                n_elem = 1
                for d in dims:
                    n_elem *= int(d)
                raw_bf16 = sf.read(n_elem * 2)
                shape_c = tuple(int(d) for d in reversed(dims))
                u16 = np.frombuffer(raw_bf16, dtype="<u2").reshape(shape_c)
                f32 = (u16.astype(np.uint32) << 16).view("<f4")
                q8 = np.ascontiguousarray(gguf.quants.quantize(f32, gguf.GGMLQuantizationType.Q8_0)).tobytes()
                if len(q8) != expected_len:
                    raise RuntimeError(f"Q8_0 byte mismatch on {nm}: {len(q8)} != {expected_len}")
                df.write(q8)
                n_conv += 1
            else:
                rem = expected_len
                while rem > 0:
                    chunk = sf.read(min(32 << 20, rem))
                    if not chunk:
                        raise IOError(f"Unexpected EOF reading {nm}")
                    df.write(chunk)
                    rem -= len(chunk)

    os.replace(tmp_dst, dst_gguf)
    print(f"[dspark] Converted {n_conv} BF16 tensors -> Q8_0 ({dst_gguf.stat().st_size / 1024**3:.2f} GiB) -> {dst_gguf}")
    return dst_gguf


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert BF16 dense projections in DSpark GGUF to Q8_0 for Basalt")
    ap.add_argument("--input", type=Path, required=True, help="Input BF16 DSpark GGUF path")
    ap.add_argument("--output", type=Path, required=True, help="Output Q8_0 DSpark GGUF path")
    args = ap.parse_args()
    convert_dspark_bf16_to_q8_0(args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
