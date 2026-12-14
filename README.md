# basalt-deepseek-kit

Conversion utilities and deterministic evaluation tools for packaging and benchmarking **DeepSeek-V4.1-Flash** (`1017` / `1214`) `.basalt` model packs on [Basalt](https://github.com/jesdga95/basalt), including heterogeneous multi-GPU peer setups (`Blackwell sm_120` + `Ada sm_89` / `Ampere sm_86`).

 Companion toolkit used to build and verify [**`jamessmhong/DeepSeek-V4.1-Flash-1214-Basalt`**](https://huggingface.co/jamessmhong/DeepSeek-V4.1-Flash-1214-Basalt).

---

## Why This Exists

Community `llama.cpp` GGUF quantizations of `DeepSeek-V4.1-Flash-1214` hit three incompatibilities when converted straight into stock Basalt (`tools/convert/convert.py`):

1. **`Q4_K` Engram Table (`per_layer_token_embd.weight`):** `llama.cpp` quantizers emit `Q4_K` (`144 B` / `256` values), whereas stock Basalt's `O_DIRECT` Engram reader (`src/models/deepseek41/engram_rows.hpp`) accepts `IQ4_NL`, `Q5_K`, `Q6_K`, `MXFP4`, or `MXFP8`.
   - **`tools/widen_engram_q4k_to_q5k.cpp`** losslessly widens `Q4_K` (`[fp16 d, fp16 dmin, scales[12], qs[128]]`) to `Q5_K` (`[fp16 d, fp16 dmin, scales[12], qh[32]=0, ql[128]=qs]`) with **0-ULP bitwise float identity** (`memcmp == 0` verified against reference dequantizers) and **zero runtime RAM overhead** (`O_DIRECT` SSD lookup).
2. **`Q8_0`-Quantized Hyper-Connections & MLA Indexer Matrices:** Basalt's `deepseek41` runtime reads the 80 hyper-connection matrices (`blk.*.hc_attn_fn.weight`, `blk.*.hc_ffn_fn.weight`) directly as `F32` and the 27 MLA compressor/indexer matrices (`attn_compressor_kv/gate`, `indexer.*`) directly as `BF16`.
   - **`tools/patch_exact_float_tensors.py`** fetches only those 107 tensors (`~268 MiB`) via parallel HTTP `Range:` byte-slices directly from official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) `.safetensors`, verifies relative RMS parity (`< 0.01`) against the shard's `Q8_0` weights, appends 32-byte-aligned native `F32`/`BF16` payloads to shard EOF, and updates the 12-byte GGUF tensor directory entries in place without rewriting 40+ GiB expert shards.
3. **`BF16` Dense Projections in `DSpark` Drafter GGUFs:** Basalt's GPU speculative drafter (`check_dspark`) requires `Q8_0` dense projections (`fc.weight`, `blk.*.attn_*`, `blk.*.ffn_*_shexp`).
   - **`tools/convert_dspark_bf16_to_q8_0.py`** copies the raw GGUF KV metadata header and all 53 non-target tensors verbatim while quantizing the 25 `BF16` dense matrices to `Q8_0`.

---

## Tools & Usage

### 1. Build the 0-ULP `Q4_K → Q5_K` Engram Widener (`C++17`, zero external dependencies)

```bash
g++ -O3 -march=native -fopenmp -std=c++17 tools/widen_engram_q4k_to_q5k.cpp -o widen_engram_q4k_to_q5k
./widen_engram_q4k_to_q5k /path/to/DeepSeek-V4.1-Flash-1214-AD-Q2_K-00003-of-00008.gguf
```

### 2. Restore Official `F32` / `BF16` Hyper-Connection & MLA Indexer Tensors

```bash
python3 tools/patch_exact_float_tensors.py \
  --shard-dir /path/to/AD-Q2_K \
  --official-repo deepseek-ai/DeepSeek-V4.1-Flash-1214
```

### 3. Convert `BF16` DSpark Drafter Projections to `Q8_0`

```bash
python3 tools/convert_dspark_bf16_to_q8_0.py \
  --input DeepSeek-V4.1-Flash-1214-DSpark.gguf \
  --output DeepSeek-V4.1-Flash-1214-DSpark-Q8_0.gguf
```

Then run Basalt's standard `tools/convert/convert.py` followed by `tools/convert/convert.py --verify` to validate all 14 sections and 1,043 tensor SHA-256 checksums.

### 4. Deterministic High-Difficulty Evaluation (`bench/hard_bench.py`)

Eliminates sampling variance (`temperature=0.0`, `seed=42`, `think=on`) across 10 problems:
- **4 AIME-level exact math problems** (Markov absorbing states on an octahedron, constrained permutations, 4-modulus CRT, Newton's 5th power sum)
- **5 algorithmic/systems Python problems** (full regex engine without `re`, min-cost max-flow with negative edges, right-associative exact rational expression parser, $O(N \log N)$ sweep-line + segment-tree rectangle union up to $10^{18}$, iterative SCC condensation + DAG DP on 20,000-node chains)
- **1 multi-constraint Korean logic scheduling JSON problem**

```bash
python3 bench/hard_bench.py --port 8093 --label peer86_ad_q2k --out result.json
```

---

## Measured 2-GPU Peer Findings (`Threadripper 3970X` + `RTX 5070 Ti 16 GB sm_120` + `RTX 3090 Ti 24 GB sm_86`, 256 GB RAM)

All packs run with **zero SSD expert spill** (`--gpu 0,1 --gpu-mode peer --kv fp8 --vision dynamic --spec 5`, `-DPEER_AMPERE=ON`):

| Pack (`DeepSeek-V4.1-Flash-1017`) | Size | VRAM Expert Slots (`Main + Peer`) | Host RAM Experts | `specbench` Mean | 16K Prefill | 23-Problem Suite (`think=on`) | Hard 10-Problem Suite (`temp=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`UD-IQ2_XXS` (~2.1 bpw)** | `265.9 GiB` | **`2,640`** (`8 + 58`/layer) | `124.0 GiB` | **`66.9 tok/s`** | **`2,394 tok/s`** | **`23/23` in `220 s` (`75.5 t/s`)** | **`10/10` in `478 s` (`75.5 t/s`)** |
| **`UD-Q2_K_XL` (~2.5 bpw)** | `320.7 GiB` | `2,160` (`6 + 48`/layer) | `155.8 GiB` | `55.5 tok/s` | `1,603 tok/s` | `23/23` in `386 s` (`68.2 t/s`) | `10/10` in `800 s` (`61.5 t/s`) |
| **`UD-IQ3_XXS` (~3.1 bpw)** | `376.5 GiB` | `1,840` (`6 + 40`/layer) | `187.1 GiB` | `47.8 tok/s` | `1,428 tok/s` | `23/23` in `442 s` (`51.6 t/s`) | `9/10` in `903 s` (`51.8 t/s`) |

**Key takeaway:** On memory-bandwidth-bound MoE setups (`16 GB + 24 GB` VRAM + `256 GB` DDR4), ~2.1–2.5 bpw packs hold more hot experts in GPU VRAM (`2,640` vs `1,840` slots, cutting single-card `382 s` down to `220 s` — a **`1.74×` wall-clock speedup**) while matching or beating 3.1-bit accuracy under deterministic `temperature=0` reasoning.

---

## License

[MIT](LICENSE)
