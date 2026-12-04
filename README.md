<p align="center">
  <img src="docs/nib-logo.svg" alt="nib" width="220" />
</p>

# Nib

**Nib** is a native, zero-framework C++17 / AMD RDNA3, RDNA3.5 & RDNA4 HIP inference engine for **Inkling 2 Mini** (26B looped hybrid-attention MoE + Vision + DSpark & DFlash 2 speculative decoding), built from scratch for **AMD RDNA3 (`gfx1100`–`gfx1103`), RDNA3.5 (`gfx1150`, `gfx1151`), and RDNA4 (`gfx1200`, `gfx1201`) GPUs**.

It runs end-to-end on **12 GB, 16 GB, 20 GB, and 24–48 GB AMD GPUs** via three native-NVFP4 GGUF tiers (`NVFP4-Mixed`, `NVFP4-23`, `NVFP4-All`), **PRISM v3 (`VQ4 + LDLQ`) 3-bit-class MoE overlays** (`PRISM-v3-All12b`, `PRISM-v3-ArmB`), and **ISTA-DASLab GSQ-RCO GGUFs** (`IQ3_S`, `IQ3_XXS`, `Q2_K_XL`, `IQ2_S`) with **zero SGPR/VGPR/private-segment register spills and zero hollow stubs** across every kernel object:
- **24–48 GB (`RX 7900 XTX`, `Radeon AI PRO R9700`, `W7900`, `W7800`):** Fits **full `262,848` context**, **`Q8_0` KV + centroid-damped Quest sparse attention (`--sparse-pages 224`)**, **lossless DSpark or DFlash 2 Multi-Token Prediction (MTP)**, and the **23-layer Vision Encoder** simultaneously inside **22.18–23.08 GiB true VRAM** (`--slots 1..8`) with a transient single-arena ViT workspace (`~132 MiB` at `1080p`, `~416 MiB` max at `4K`, freed immediately after each encode).
- **20 GB (`RX 7900 XT`):** With `NVFP4-23` (`14.99 GiB`, `0.00483` KLD), unlocks **full `262,848` `q4_1`/`q4_0` context + MTP across `--slots 1..8`** (`163.2` solo / `200.9` `c = 4` / `206.4 tok/s` `c = 8` agg) and **`4K` / `2560²` Vision + MTP at `262,848`** with `0 MB` GTT spill.
- **12–16 GB (`RX 9070 XT`, `RX 7800 XT`, `RX 9060 XT`, `RX 7700 XT`, Strix Halo `gfx1151`):** With **PRISM v3 (`VQ4 + LDLQ`)** (`8.90 GiB` All-12b / `7.95 GiB` Arm B overlays; `10.53` / `9.58 GiB` total GPU weights, `0.0285` / `0.0429` KLD vs. `NVFP4-Mixed`), fits **full `262K` `q8_0` KV + DFlash 2 / DSpark MTP inside `14.92–16.01 GiB` VRAM** (`115–120 tok/s` plain / `146.5–158.5 tok/s` DFlash 2, `4,416–4,502 tok/s` `pp1024` on RX 7900 XTX) — or runs on **12 GB GPUs** (`9.58 GiB` resident or hybrid GPU+CPU via `--prism-vram-experts`). With **ISTA-DASLab GSQ-RCO** (`8.36–10.64 GiB` files, `8.36–10.49 GiB` weights in VRAM), unlocks **106K–262K pure-VRAM `q8_0` KV context + DSpark or DFlash 2 MTP** (`134.6–140.5 tok/s` BetterBench weighted decode, `4,351–4,829 tok/s` RDNA4 FP8 WMMA prefill up to `204K` prompt tokens on RX 9070 XT). With **`NVFP4-All`** (`14.52 GiB`, `0.00529` KLD), runs up to `73,728` `q4_0` / `45,056` `q4_1` (`5,781–5,981 tok/s` RDNA4 FP8 prefill, `98.0 tok/s` decode, `163.8 tok/s` `c = 4` agg on RX 9070 XT) and `69,632` (`RX 7800 XT`) / `73,728` (`RX 9060 XT`) plus `1080p/1440p` Vision with `0 MB` excess GTT spill.

---

## Performance Benchmarks (RX 7900 XTX, 262k Context)

Measured natively on an **AMD Radeon RX 7900 XTX** with BetterBench (`0.6.1`, corpus `v1.0`, `--greedy`, cold nonce prefix cache, `--slots 8 -c 262848 --kv-type q8_0 --sparse-pages 224`, lossless DSpark MTP + Vision loaded, `23.08 GiB` total app VRAM):

- **Single-Stream Weighted Decode (`c = 1`)**: **186.8 tok/s** median (`TTFT p50: 69.0 ms`, `update p99: 23.2 ms`) via static HIP Graph + lossless DSpark MTP fast path
- **4-Way Parallel Streaming (`c = 4`)**: **223.9 tok/s aggregate** (**58.4 tok/s** per stream median, **104.7 ms** TTFT p50, `32/32` OK)
- **8-Way Parallel Streaming (`c = 8`)**: **268.0 tok/s aggregate** (**36.0 tok/s** per stream median, **138.2 ms** TTFT p50, `32/32` OK, `32k`/slot)
- **Peak Category Decode**: **223.8 tok/s** (`json`), **213.1 tok/s** (`file_edit`), **206.0 tok/s** (`math`), **191.2 tok/s** (`code`), **188.0 tok/s** (`summarization`)
- **262k Long-Context Prefill (`sparse-224`)**: **4,234.8 tok/s** peak (`8k`) → **3,645.3 tok/s** (`64k`, exact dense FA) → **3,389.5 tok/s** at **261,526 actual tokens** (`77.16 s` TTFT, exact WMMA Quest scorer)
- **256k Noisy Needle Recall (`--sparse-pages 224`)**: **3/3 exact needles** at **251,659 noisy tokens** (`3%`, `48%`, `91%` depth) at **152.4 tok/s** MTP decode

### Single-Stream Decode (`batch = 1`, lossless DSpark MTP, `--slots 8`, `sparse-224`)

| Category | TTFT p50 (ms) | Update p99 (ms) | Decode Median (tok/s) |
|---|--:|--:|--:|
| `json` | 68.1 | 24.0 | **223.8** |
| `file_edit` | 70.7 | 24.3 | **213.1** |
| `math` | 62.6 | 23.2 | **206.0** |
| `code` | 66.3 | 23.7 | **191.2** |
| `summarization` | 73.7 | 24.0 | **188.0** |
| `reasoning` | 72.0 | 22.3 | **175.3** |
| `chat` | 73.3 | 23.8 | **158.5** |
| `prose` | 67.5 | 21.3 | **137.9** |
| **Combined (weighted)** | **69.0** | **23.2** | **186.8** |

### Multi-Slot Continuous Batching Concurrency Sweep (`--slots 8`, `32k/slot` concurrent · `262k` solo)

| Concurrency | Completed | Aggregate (tok/s) | Per-Stream Median (tok/s) | TTFT p50 (ms) | Execution Path |
|--:|--:|--:|--:|--:|---|
| `c = 1` | 32/32 | **172.7** | **185.8** | **71.6** | Solo fast path: static HIP Graph + DSpark MTP (up to 262k ctx) |
| `c = 2` | 32/32 | **168.5** | **87.1** | **87.1** | Batched 2-slot static HIP Graph (1× weight stream) |
| `c = 4` | 32/32 | **223.9** | **58.4** | **104.7** | Batched 4-slot static HIP Graph (1× weight stream) |
| `c = 8` | 32/32 | **268.0** | **36.0** | **138.2** | Batched 8-slot static HIP Graph (1× weight stream) |

### Prompt Processing (Prefill) Ladder — 2k to 262k (`--sparse-pages 224`)

| Actual Prompt Tokens | TTFT p50 (ms) | Prefill Median (tok/s) | Attention Mode |
|--:|--:|--:|---|
| 2,079 | 523.1 | **3,974.6** | Exact dense FA |
| 8,054 | 1,902.0 | **4,234.8** | Exact dense FA |
| 16,061 | 3,891.2 | **4,127.6** | Exact dense FA |
| 32,142 | 8,099.3 | **3,968.4** | Exact dense FA |
| 64,042 | 17,568.3 | **3,645.3** | Exact dense FA |
| 128,168 | 36,611.9 | **3,500.8** | Centroid-damped Quest (`sp224`, WMMA scorer) |
| 261,526 | 77,157.4 | **3,389.5** | Centroid-damped Quest (`sp224`, WMMA scorer) |

> **RDNA3 `--ubatch 1024` Prefill Upgrade (`nib bench`, RX 7900 XTX `gfx1100`, `q8_0` KV + `--sparse-pages 224`):** Pipelined FP16 IQ MoE prefill (`TM=32/64/128` + bit-exact packed FP16 IQ dequant), zero-extra-scratch FA split-K `>512`, and 8-warp `<128,128,4,2>` dense Q8 WMMA lift `pp1024` across the board with **bit-exact** `ub=512` parity and `100%` top-1 match at `d = 261,120`:
> - **`NVFP4-Mixed`:** `4,702 → 5,246 tok/s` (`+11.6%` at `d = 0`), `3,506 → 3,796 tok/s` (`+8.3%` at `131K`), `3,350 → 3,452 tok/s` (`+3.0%` at `261K`)
> - **`NVFP4-23`:** `4,836 → 5,499 tok/s` (`+13.7%` at `d = 0`, peak `5,537`), `3,617 → 3,983 tok/s` (`+10.1%` at `131K`), `3,354 → 3,603 tok/s` (`+7.4%` at `261K`)
> - **`GSQ-RCO IQ3_S`:** `3,578 → 5,206 tok/s` (**`+45.5%`** at `d = 0`, peak `5,354`), `2,858 → 3,812 tok/s` (**`+33.4%`** at `131K`), `2,672 → 3,492 tok/s` (**`+30.7%`** at `261K`)
> - **`GSQ-RCO IQ2_S`:** `3,677 → 5,372 tok/s` (**`+46.1%`** at `d = 0`, peak `5,397`), `2,885 → 3,868 tok/s` (**`+34.1%`** at `131K`), `2,688 → 3,521 tok/s` (**`+31.0%`** at `261K`)

Full BetterBench report (RX 7900 XTX): [`docs/betterbench_slots8_262k.html`](docs/betterbench_slots8_262k.html) · [`docs/betterbench_slots8_262k.json`](docs/betterbench_slots8_262k.json).

### Multi-GPU Real-Silicon Summary (RDNA3 & RDNA4, Full BetterBench `0.6.1`)

| GPU | Arch / VRAM | Quant & Config | Non-MTP `tg128` (d0 → deep) | BetterBench Single-Stream | Peak Aggregate | Prefill (`pp512` d0 → deep) | Full Report |
|---|---|---|---:|---:|---:|---:|---|
| **RX 7900 XTX** | `gfx1100` · 24 GB | `NVFP4-Mixed` · `s8 -c 262848 q8_0` + MTP | `~141 → 134 tok/s` | **`186.8 tok/s`** *(MTP)* | **`268.0 tok/s`** (`c = 8`) | `4,235 → 3,390 tok/s` (`261K`) | [`docs/rx7900xtx/`](docs/rx7900xtx/README.md) |
| **RX 7900 XT** | `gfx1100` · 20 GB | **`NVFP4-23`** · `s8 -c 262848 q4_1` + MTP | `124.5 → 116.3 tok/s` (`256K`) | **`163.2 tok/s`** *(MTP)* | **`206.4 tok/s`** (`c = 8`) | `4,577 → 3,215 tok/s` (`204K`) | [`docs/rx7900xt/`](docs/rx7900xt/README.md) · [`NVFP4-23`](docs/rx7900xt/nvfp4_23_2026-11-26/README.md) |
| **RX 9070 XT** | `gfx1201` · 16 GB | **`GSQ-RCO` (`IQ2_S`–`IQ3_S`)** · `s1` `106K–262K` **`q8_0`** + DSpark / DFlash 2 | `95.3–97.7 tok/s` *(base)* | **`134.6–140.5 tok/s`** *(MTP)* | — *(solo `s1`)* | **`5,290 → 4,351–4,829 tok/s`** (`82K–204K`, FP8) | [`docs/rx9070xt/`](docs/rx9070xt/README.md) |
| **RX 9070 XT** | `gfx1201` · 16 GB | **`NVFP4-All`** · `s1 -c 73728` / `s4 -c 49152 q4_0` (`45K q4_1` FP8) | `95.5 → 93.4 tok/s` (`72.7K`) | **`98.0 tok/s`** *(no MTP)* | **`163.8 tok/s`** (`c = 4`) | **`5,981 → 5,781 tok/s`** (`34K`, FP8) | [`docs/rx9070xt/`](docs/rx9070xt/README.md) |
| **RX 7800 XT** | `gfx1101` · 16 GB | **`NVFP4-All`** · `s1 -c 69632` / `s8 -c 12288` | `97.9 → 93.1 tok/s` (`68.6K`) | **`97.9 tok/s`** *(no MTP)* | **`174.8 tok/s`** (`c = 8`) | `3,251 → 2,452 tok/s` (`53K`) | [`docs/rx7800xt/`](docs/rx7800xt/README.md) |
| **RX 9060 XT** | `gfx1200` · 16 GB | **`NVFP4-All`** · `s1 -c 73728` / `s4 -c 49152 q4_0` | `55.8 → 53.7 tok/s` (`72.7K`) | **`56.1 tok/s`** *(no MTP)* | **`93.9 tok/s`** (`c = 4`) | `2,852 → 2,243 tok/s` (`56K`) | [`docs/rx9060xt/`](docs/rx9060xt/README.md) |

---

## Capability & Long-Context Verification (`gbench`, RX 7900 XTX, `sparse-224`)

Verified end-to-end against [`google-deepmind/gbench`](https://github.com/google-deepmind/gbench) (`v0.5.0.post1`) over an **8h 12m** continuous soak (**2,289 requests**, **30.97M prompt tokens**, **2.80M completion tokens**, **0 HTTP/engine errors**, **0 empty replies**, **21.50 GiB** startup → **22.45 GiB** high-res multimodal peak VRAM with `--slots 1 -c 262848 --kv-type q8_0 --sparse-pages 224 --mtp --mmproj`):

| Suite | Mode / Scope | Nib (`NVFP4-Mixed` + `Q8_0` `sp224`) | Median Decode | Reference / Notes |
|---|---|---:|---:|---|
| **`arc_agi`** | Thinking · 20 tasks (21 pairs × 2) | **85.00%** *(85.71% pair pass@2)* | **197.5 tok/s** | Official ARC-AGI v1: **84.5%** |
| **`screenspot`** | Thinking · 200 targets (ScreenSpot-v2) | **88.50%** (`177/200`) | **114.3 tok/s** | Official ScreenSpot-Pro: **76.5%** |
| **`mrcr`** | Thinking · 120 stratified (`4K–256K`) | **83.44%** pooled | **94.0 tok/s** | `2-needle 64K–128K`: **100.0%**; `4-needle 64K–128K`: **99.74%**; `8-needle 128K–256K`: **37.28%** *(skips >256K)* |
| **`mmmu_pro`** | Thinking · 50 Qs × 4 modes (200 reqs) | **69.00%** *(72.0% Vision / 66.0% Std-10)* | **145.9 tok/s** | Official full 1,730 Std-10: **74.9%** |
| **`longbench_v2_code`** | Thinking · **Full 50/50** Code Repo | **62.00%** non-CoT / **60.00%** CoT | **123.1 tok/s** | Official all-domain LongBench-v2: **66.9%** |
| **`gsm8k`** | Non-thinking greedy · 200 (8-shot CoT) | **93.00%** (`186/200`) | **138.5 tok/s** | Canonical `lm-eval` 8-shot CoT |
| **`ifeval`** | Non-thinking greedy · **Full 541/541** | **71.53%** strict / **77.08%** loose | **126.4 tok/s** | **79.38%** instr-strict / **83.69%** instr-loose |
| **`serving perf`** | `--preset quick` (`b=1`, Text / Vision) | **68.4 ms** / **313.9 ms** TTFT p50 | **123.6** / **95.6 tok/s** | TPOT p50: **7.96 ms** (Text) / **7.82 ms** (Vision) |
| **`golden`** | Smoke test (15 applicable cases) | **14 / 15 PASS** (**93.3%**) | — | `chat_template 4/4`, `tool_use 2/2`, `vision 1/1` |

### Quantization & Engine Fidelity (WikiText-2, `40 × 512`)

**Near-lossless to `Q8_0` across all three NVFP4 tiers** (`0.0033–0.0053` Mean KLD, `97.0–97.5%` same top-1 token while saving `9.49–11.39 GiB` vs. `Q8_0`), and **Nib** matches `Q8_0` perplexity to within `0.0027` (`6.7727` vs `6.7754`). Even the smallest **`NVFP4-All`** (`14.52 GiB`) delivers **nearly half the KLD** of `16.42 GiB` standard 4-bit GGUFs (`IQ4_NL`, `UD-Q4_K_XL`).

| Quant | NVFP4 / Q8_0 MoE | Disk Size | Mean KLD | Same Top-1 | WikiText-2 PPL | Reference |
|---|---|---:|---:|---:|---:|---|
| **Nib Pack (`NVFP4-Mixed`)** | `L0–19` / `L20–23` | **17.63 GB** (`16.42 GiB`) | **`0.0033`** *(3-way: `0.00347`)* | **`97.46%`** | **`6.7696`** *(Nib: **`6.7727`**)* | vs. `ggml-org` `Q8_0` (`40 × 512`) |
| **Nib Pack (`NVFP4-23`)** | `L0–22` / `L23` | **16.10 GB** (`14.99 GiB`) | **`0.00483`** | **`97.10%`** | **`6.7758`** | vs. `ggml-org` `Q8_0` (`40 × 512`) |
| **Nib Pack (`NVFP4-All`)** | `L0–23` / none | **15.59 GB** (`14.52 GiB`) | **`0.00529`** | **`96.98%`** | **`6.7791`** | vs. `ggml-org` `Q8_0` (`40 × 512`) |
| **Nib Pack (`PRISM-v3-All12b`)** | `24×12b` VQ4 + LDLQ | **9.56 GB** (`8.90 GiB` ov) | **`0.02846`** | **`92.95%`** *(Top-5 `99.83%`)* | **`6.8682`** | vs. `NVFP4-Mixed` (`40 × 512`, Nib) |
| **Nib Pack (`PRISM-v3-ArmB`)** | `24×10b/12b` VQ4 + LDLQ | **8.54 GB** (`7.95 GiB` ov) | **`0.04288`** | **`91.31%`** *(Top-5 `99.64%`)* | **`6.9396`** | vs. `NVFP4-Mixed` (`40 × 512`, Nib) |
| [`ggml-org` `IQ4_NL`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) | standard 4-bit | 17.63 GB (`16.42 GiB`) | `0.0095` | `95.5%` | — | vs. `BF16` upcast (`40 × 512`) |
| [`unsloth` `UD-Q4_K_XL`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | dynamic 4-bit | 17.63 GB (`16.42 GiB`) | `0.0107` | `98.0%` | — | vs. `UD-Q8_K_XL` (Unsloth held-out) |
| [`ggml-org` `Q8_0`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) *(ref)* | all 8-bit | 27.82 GB (`25.91 GiB`) | `0.0030` | `97.6%` | `6.7754` | vs. `BF16` upcast (`40 × 512`) |

#### PRISM v3 (`VQ4 + LDLQ`) Real-Silicon Performance (RX 7900 XTX, `262K` `q8_0` KV, `--sparse-pages 224`)

| Model | Total VRAM (`262K` `q8_0` KV) | `pp512` (`d=0` → `261K`) | `pp1024` (`d=0` → `261K`) | `tg128` (`d=0` → `261K`) | `DFlash 2` (`n=384`, VRAM) | `DSpark` (`n=384`, VRAM) |
|---|---:|---:|---:|---:|---:|---:|
| **`PRISM-v3-All12b`** | **15.31–15.61 GiB** | `3,786` → `2,790 tok/s` | **`4,416`** → `3,176 tok/s` | **`115.1`** → `108.2 tok/s` | **`146.5 tok/s`** (`2.83` acc, **`15.86 GiB`**) | `137.2 tok/s` (`2.17` acc, `16.01 GiB`) |
| **`PRISM-v3-ArmB`** | **14.36–14.66 GiB** | `3,805` → `2,810 tok/s` | **`4,502`** → `3,201 tok/s` | **`119.6`** → `112.8 tok/s` | **`158.5 tok/s`** (`3.35` acc, **`14.92 GiB`**) | `144.3 tok/s` (`2.51` acc, `15.06 GiB`) |
| `GSQ-RCO-IQ3_S` *(ref)* | 15.27–15.58 GiB | `4,495` → `3,167 tok/s` | `5,046` → `3,514 tok/s` | `104.2` → `98.4 tok/s` | `167.9 tok/s` (`3.46` acc, `15.81 GiB`) | `169.9 tok/s` (`2.76` acc, `15.95 GiB`) |
| `NVFP4-Mixed` *(ref)* | 21.12–21.42 GiB | `4,818` → `3,317 tok/s` | `5,302` → `3,612 tok/s` | `133.5` → `124.6 tok/s` | `167.3 tok/s` (`2.63` acc, `21.68 GiB`) | `161.9 tok/s` (`2.10` acc, `21.82 GiB`) |

<details>
<summary>Full KLD distributions &amp; methodology</summary>

- **Setup**: `llama-perplexity --kl-divergence` on WikiText-2 test (`40` chunks × `512` ctx, `10,200` scored tokens), comparing all three NVFP4 GGUFs head-to-head against identical `ggml-org` `Inkling-2-Mini-Q8_0.gguf` reference logits (`PPL = 6.7754 ± 0.1661`), plus `nib ppl` (`q8_0` KV, `--sparse-pages 224`) on the identical 40 chunks.
- **`NVFP4-Mixed` (local XTX / 3-way control)**: Mean `0.003289 ± 0.000086` (`0.003470 ± 0.000166` 3-way) · Median `0.001262` (`0.001255`) · p95 `0.012395` (`0.012520`) · p99 `0.032347` (`0.032821`) · Log-PPL Corr **`99.86%`** · RMS Δp `1.416%` (`1.521%`).
- **`NVFP4-23` (`-1.43 GiB` vs. Mixed)**: Mean `0.004832 ± 0.000159` · Median `0.001933` · p90 `0.010844` · p95 `0.018106` · p99 `0.043524` · Log-PPL Corr **`99.84%`** · ΔPPL `+0.0097 ± 0.0095` · RMS Δp `1.757%`.
- **`NVFP4-All` (`-1.90 GiB` vs. Mixed)**: Mean `0.005289 ± 0.000161` · Median `0.002264` · p90 `0.011927` · p95 `0.019255` · p99 `0.046761` · Log-PPL Corr **`99.83%`** · ΔPPL `+0.0131 ± 0.0098` · RMS Δp `1.803%`.
- **`PRISM-v3-All12b` / `PRISM-v3-ArmB` (`-5.81 / -6.76 GiB` VRAM vs. Mixed)**: Measured on `40 × 512` (`10,200` tokens) vs. `NVFP4-Mixed` (`PPL = 6.7647`). `All-12b`: Mean KLD `0.028463` · Median `0.012458` · p95 `0.099151` · Top-1 `92.95%` · Top-5 `99.83%` · Logit Cosine `0.9905`. `Arm B`: Mean KLD `0.042882` · Median `0.018665` · p95 `0.151393` · Top-1 `91.31%` · Top-5 `99.64%` · Logit Cosine `0.9865`.
- **Linear layer slope**: Quantizing `L20–22` adds `+0.00136` Mean KLD (`+0.00095` KLD/GiB); quantizing `L23` adds only **`+0.00046`** Mean KLD (`+0.00097` KLD/GiB), making `NVFP4-All` an easy win on 16 GB cards (`3–4×` more context and working Vision).
- **Note**: `BF16` (`52.2 GB`) is an upcast of Thinking Machines' native `NVFP4 (L0..19) + MXFP8 (L20..23)` release, and `Q8_0` sits at `0.0030` KLD against it. Cross-repo figures are shown for context only (`ggml-org` measures against `BF16`; this pack and Unsloth measure against 8-bit references; Unsloth evaluates on a separate held-out set).

</details>

Full breakdown (including MRCR per-bin heatmap, `nexusraven_api_eval`, `docvqa`, `chartqa`, and trace notes): [`docs/GBENCH_EVAL.md`](docs/GBENCH_EVAL.md).

---

## Architecture

- **Custom RDNA3, RDNA3.5 & RDNA4 HIP Kernels (`gfx1100`–`gfx1103`, `gfx1150`–`gfx1151`, `gfx1200`, `gfx1201`)**: Hand-written Wave32 kernels (`v_dot4_i32_i8`, `v_dot2_f32_f16`, native RDNA3 256-bit and RDNA4 128-bit FP16 WMMA prefill with `--ubatch 1024`, pipelined `TM=32/64/128` FP16 IQ MoE + bit-exact packed FP16 IQ dequant, **PRISM v3 VQ4+LDLQ grouped FP16 WMMA prefill + `half4` LDS decode + deduplicated batched verify**, 8-warp `<128,128,4,2>` dense Q8 WMMA, plus **RDNA4 native FP8 WMMA prefill** via `--fp8-prefill --ubatch 1024` on `gfx1200`/`gfx1201`, fused RMSNorm+QKV, fused MoE gate/up/down, zero-extra-scratch split-K FlashAttention with relative bias and sinks, and arch-native L0/L1 cache coherence) with **WGP-aware co-residency guards** (safe across 48/42/35/32/30/16-WGP GPUs) and **0 register spills / 0 hollow stubs** verified via `scripts/spill_audit.sh`.
- **16-Byte-Aligned GPU SoA Repacking (Dynamic NVFP4, Q8_0, PRISM v3 VQ4+LDLQ, and ISTA-DASLab GSQ-RCO)**: Loads `NVFP4-Mixed` (`L0..19` NVFP4), `NVFP4-23` (`L0..22` NVFP4), `NVFP4-All` (`L0..23` NVFP4), or **ISTA-DASLab GSQ-RCO GGUFs** (`IQ3_S`, `IQ3_XXS`, `Q2_K_XL`, `IQ2_S`) directly via `mmap` and repacks weights on GPU into coalesced layouts. Pass `--prism-overlay <file.prism_vq4>` (or `INKLING_PRISM_OVERLAY`) to replace all 24 MoE layers with a **PRISM v3 VQ4+LDLQ** 4D vector-quantized overlay (`10b` 2.625 bpw / `12b` 3.125 bpw, FWHT-128 incoherence rotation, optional zero-repack hybrid GPU + AVX-512/AVX2 CPU cold-expert offload via `--prism-vram-experts <0..128>`).
- **Full-Graph Static HIP Graphs**: Single-token decode (288–452 nodes), batched MTP verification (`m=2..8`, 698–1208 nodes), DSpark & DFlash 2 draft/commit steps, and per-slot-combination multi-stream decode (`B=2..8`) execute with near-zero CPU launch overhead.
- **Multi-Slot Continuous Batching (`--slots 1..8`)**: Zero-copy Global KV + Quest page partitioning (`65,536` tokens/slot at 4 slots, `32,768` tokens/slot at 8 slots, full `262,848` context on slot 0 when solo), per-slot SWA rings + short-conv histories + prefix KV caches, chunked prefill interleaving, and automatic switch between solo MTP and batched multi-slot HIP Graphs. Prefix caches cover **multimodal** prompts too: image segments are keyed by a 128-bit content hash, so a conversation that keeps re-sending the same image(s) replays the cached KV instead of re-running the ViT and prefill on every turn.
- **262k Centroid-Damped Quest Sparse Global Attention + SWA**: Sliding-window attention (`1536` cap) paired with native NoPE-basis centroid-damped Quest (`k_mean`, `k_rad`, $\alpha = 0.25$, up to 254 pages; recommended `--sparse-pages 224`) on global attention layers and FWHT-rotated `Q8_0` / `Q4_1` KV cache. Prefill runs **exact dense FA** up to 64K tokens and an exact per-token FP16 WMMA scorer (`>= 224` pages) beyond 64K.
- **Lossless DSpark & DFlash 2 MTP Speculative Decoding (Any Temperature)**: Pass either `--mtp models/mtp.safetensors` (3-layer **DSpark** drafter with 32,834-token shortlist head, `~687 MiB` VRAM) or `--mtp models/dflash2` (5-layer **DFlash 2** parallel block drafter with dynamic 2-tap convolutions, bidirectional SWA-2048, and Candidate Path Selector, `~549 MiB` VRAM) — Nib auto-detects the drafter format from the safetensors header. Both use adaptive confidence-threshold drafting (1–7 draft tokens/round), exact target-model verification + rollback, and lossless rejection sampling at `temperature = 0` and `temperature > 0`.
- **Native Vision Encoder (Aliased Single-Arena Workspace)**: 23-layer ViT (`mmproj-Inkling-2-Mini-Q8_0.gguf`) wired directly into both the CLI and OpenAI multimodal chat API. Non-overlapping ViT activation buffers are packed into a single 256-byte-aligned transient workspace (`~132 MiB` at `1080p`, `~416 MiB` max at `4K`/`2560×2560` — `-56%` peak scratch, bit-identical) that is freed immediately after each encode (leaving only `11–36 MiB` for the projected embeddings), with graceful `HTTP 400` protection if an image exceeds free VRAM.
- **16–20 GB Tight-VRAM Awareness (`--cpu-embd` & `< 22 GiB` Auto-Defaults)**: Zero behavioral change on `>= 22 GiB` GPUs. On `< 22 GiB` cards (such as 20 GB RX 7900 XT or 16 GB RX 9070 XT / RX 7800 XT / RX 9060 XT), unset flags automatically select `q4_1` KV, size `-c` to preserve safe headroom (including worst-case ViT workspace), and enable `--cpu-embd` (GPU-mapped pinned host RAM for `token_embd.weight`, saving `469.3 MiB` VRAM at `< 0.8%` plain decode delta while keeping `lm_head` in VRAM). Startup logs and `/health` report exact `llm + mtp + vision` VRAM, live `hipMemGetInfo` free VRAM, and PCIe GTT spillover warnings.
- **Built-in OpenAI-Compatible HTTP Server & Web UI**: Zero-dependency C++ HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/api/activity`, `/api/logs`, `/api/outputs`, `/api/reset-kv`) with live per-slot telemetry and an embedded SPA (Activity, Playground Chat with HTML Live Preview + Save-As folder picker + Files drawer, Load Test, Models, Logs, Performance, Settings, Light/Dark + 11 theme presets).

---

## Hardware Requirements & Supported GPUs

| GPU | Arch | CUs / VRAM | Recommended Quant | Verification | Recommended Config |
|---|---|---:|---|---|---|
| **RX 7900 XTX** | `gfx1100` (RDNA3) | 96 CU / 24 GiB | `NVFP4-Mixed` | **Measured on hardware** ([report](docs/rx7900xtx/README.md)) | Full `262,848` ctx + `Q8_0` KV + `--sparse-pages 224` + MTP + 4K Vision (`22.18–23.08 GiB` @ `--slots 1..8`; add `--ubatch 1024` for peak prefill; WSL2 WDDM: `-c 196608` or `--cpu-embd`) |
| **RX 7900 XT** | `gfx1100` (RDNA3) | 84 CU / 20 GiB | **`NVFP4-23`** *(or `Mixed`)* | **Measured on hardware** ([Mixed](docs/rx7900xt/README.md) · [NVFP4-23](docs/rx7900xt/nvfp4_23_2026-11-26/README.md)) | **`NVFP4-23`:** full **`262,848`** `q4_1`/`q4_0` + MTP across `--slots 1, 4, 8` (`163.2` solo / `206.4 tok/s` `c = 8` agg) + **`4K`/`2560²` Vision + MTP at `262K` (`s1`)**; `q8_0` up to `256K` (`no MTP`) / `201K` (`+ MTP`). **`NVFP4-Mixed`:** auto-defaults `65K q4_1` `s4` + MTP + `4K` Vision (`128K` `1080p`) |
| **RX 9070 XT** | `gfx1201` (RDNA4) | 64 CU / 16 GiB | **`GSQ-RCO` (`IQ3_S`–`IQ2_S`)** or **`NVFP4-All`** | **Measured on hardware** ([report](docs/rx9070xt/README.md)) | Build with `-DGPU_TARGET=gfx1201`; **`GSQ-RCO` + `--fp8-prefill --ubatch 1024`**: **`106K–262K` `q8_0` KV + DSpark or DFlash 2** (`134.6–140.5 tok/s` decode, `4,351–4,829 tok/s` deep prefill, 100% VRAM). **`NVFP4-All`**: up to `73,728` `q4_0` / `45,056` `q4_1` FP8 (`98.0 tok/s`, `--slots 4` `163.8 tok/s` agg, no MTP) |
| **RX 7800 XT** | `gfx1101` (RDNA3) | 60 CU / 16 GiB | **`GSQ-RCO`** or **`NVFP4-All`** | **Measured on hardware** ([report](docs/rx7800xt/README.md)) | Build with `-DGPU_TARGET=gfx1101`; **`NVFP4-All`** up to `69,632` `q4_0` (`97.9 tok/s`), `--slots 8` `174.8 tok/s` agg; **`GSQ-RCO`** unlocks deep `q8_0` + DSpark/DFlash 2 on 16 GB |
| **RX 9060 XT (16 GB)** | `gfx1200` (RDNA4) | 32 CU / 16 GiB | **`GSQ-RCO`** or **`NVFP4-All`** | **Measured on hardware** ([report](docs/rx9060xt/README.md)) | Build with `-DGPU_TARGET=gfx1200`; **`NVFP4-All`** up to `73,728` `q4_0` (`56.1 tok/s`), `--slots 4` `93.9 tok/s` agg; **`GSQ-RCO`** + `--fp8-prefill` unlocks deep `q8_0` + MTP |
| **Radeon AI PRO R9700** | `gfx1201` (RDNA4) | 64 CU / 32 GiB | `NVFP4-Mixed` | **Silicon-verified `gfx1201`** (RX 9070 XT + [projection](docs/rx9070xt/README.md#3-theoretical-projection--amd-radeon-ai-pro-r9700-32-gb-gfx1201)) | Drop-in `-DGPU_TARGET=gfx1201`; fits full `262,848` `Q8_0` KV + `--sparse-pages 224` + MTP + 4K Vision + `--slots 8` (`~23.4 GiB` peak, ~8 GiB free) *(theoretical — R9700 hardware not yet tested)* |
| **Radeon PRO W7900 / W7800** | `gfx1100` (RDNA3) | 96 / 70 CU · 48 / 32 GiB | `NVFP4-Mixed` | **Simulated** (`sim_gpu.sh`) | Full `262,848` ctx + `Q8_0` KV + `--sparse-pages 224` + MTP + 4K Vision (`22.18–23.08 GiB`) |

> **Note on RDNA3 & RDNA4 GPUs**: Five distinct AMD GPUs spanning RDNA3 and RDNA4 — **RX 7900 XTX (`gfx1100`, 24 GB)**, **RX 7900 XT (`gfx1100`, 20 GB)**, **RX 9070 XT (`gfx1201`, 16 GB)**, **RX 7800 XT (`gfx1101`, 16 GB)**, and **RX 9060 XT (`gfx1200`, 16 GB)** — have been verified and benchmarked end-to-end on real silicon (`./build/nib_kernel_test` 9/9 PASS, `nib bench`, and full BetterBench `0.6.1` single-stream, multi-slot concurrency, and long-context prefill). Multi-arch fatbin builds (`gfx1100;gfx1101;gfx1200;gfx1201`) pass `./scripts/spill_audit.sh` with **0 spills / 0 private bytes / 0 stubs across all 24 kernel objects** on both **ROCm 7.2.4 / AMD clang 22** and **HIP 7.16 / AMD clang 24**. See [`docs/rx9070xt/README.md`](docs/rx9070xt/README.md) for the **Radeon AI PRO R9700 (32 GB)** theoretical projection — real-hardware R9700 reports are welcome!

- **Vision VRAM**: `mmproj-Inkling-2-Mini-Q8_0.gguf` takes **`0.32 GiB`** at startup. During each image encode, [`VisionEncoder`](src/vision_encoder.cpp) allocates a single aliased workspace (**`~132 MiB`** at `1080p`, **`~234 MiB`** at `1440p`, **`~416 MiB`** max at `4K`/`2560×2560`) and frees it immediately after encoding (`0 MiB` retained workspace; only the `11–36 MiB` projected embedding buffer stays resident). Pass `--vision-keep-scratch` to keep the workspace resident across images.
- **16–20 GB Tight-VRAM Tuning**: Passing `--cpu-embd` places `token_embd.weight` (`469.3 MiB`) in GPU-mapped pinned host RAM (`lm_head` stays in VRAM) at `< 0.8%` plain decode cost; pass `--no-cpu-embd` to keep embeddings in VRAM on `< 22 GiB` cards.
- **System RAM**: **~390 MiB** steady-state RSS (**~860 MiB** with `--cpu-embd`; ~`2.0–2.5 GiB` transient during startup staging). Runs on **8 GiB** systems; **32 GiB+** keeps the `14.5–16.4 GiB` `mmap`'d GGUF warm in Linux page cache for fast (~2s) restarts.

---

## Building

### Prerequisites
- Linux x86_64 with AMD ROCm (`hipcc`, `amdhip64`, `llvm-objcopy`, `clang-offload-bundler`, `llvm-readobj`)
- CMake ≥ 3.21 and a C++17 host compiler
- AMD RDNA3 (`gfx1100`–`gfx1103`) or RDNA4 (`gfx1200`, `gfx1201`) GPU (default target `gfx1100`)

> **ROCm / Compiler note:** Zero-spill, zero-stub builds (`./scripts/spill_audit.sh` passing across all 24 kernel objects: 0 SGPR/VGPR spills, 0 private bytes, 0 hollow stubs) are verified on both **HIP 7.16 / AMD clang 24** and stable **ROCm 7.2.4 / AMD clang 22** (on Ubuntu 24.04 ROCm 7.2.4 PIE toolchains, pass `-DCMAKE_EXE_LINKER_FLAGS="-no-pie"` if clang emits non-PIE HIP host stubs).

### Compile & Spill Audit
```bash
# RDNA3 (default: gfx1100; use -DGPU_TARGET=gfx1101 for RX 7800 XT)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./scripts/spill_audit.sh
./build/nib_kernel_test
```

Build for **AMD RDNA4** (e.g. Radeon AI PRO R9700 / RX 9070 XT = `gfx1201`, RX 9060 XT = `gfx1200`), or a multi-arch fatbin:
```bash
# Single RDNA4 target
cmake -B build -DROCM_PATH=/opt/rocm -DGPU_TARGET=gfx1201
cmake --build build -j
./scripts/spill_audit.sh
./build/nib_kernel_test

# Multi-arch RDNA3 + RDNA4 fatbin (all 4 verified targets)
cmake -B build -DGPU_TARGET="gfx1100;gfx1101;gfx1200;gfx1201"
cmake --build build -j
./scripts/spill_audit.sh
```

---

## Weights Setup

Download the GGUF tier for your GPU's VRAM from Hugging Face — either [`degenmeowster/Inkling-2-Mini-Nib-Pack`](https://huggingface.co/degenmeowster/Inkling-2-Mini-Nib-Pack) (NVFP4 tiers + **PRISM v3 VQ4+LDLQ overlays** + DSpark MTP + Vision) or [`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) (2–3 bit GSQ-RCO quants for deep `q8_0` context + MTP on 16 GB GPUs) — and optionally the **DFlash 2** drafter ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)):

```bash
# 24–48 GB GPUs (RX 7900 XTX, R9700, W7900, W7800) — NVFP4-Mixed + DSpark MTP + Vision
hf download degenmeowster/Inkling-2-Mini-Nib-Pack --local-dir models \
  --include "Inkling-2-Mini-NVFP4-Mixed.gguf" "mtp.safetensors" "draft_shortlist.bin" "mmproj-Inkling-2-Mini-Q8_0.gguf"

# 20 GB GPUs (RX 7900 XT) — NVFP4-23 + DSpark MTP + Vision
hf download degenmeowster/Inkling-2-Mini-Nib-Pack --local-dir models \
  --include "Inkling-2-Mini-NVFP4-23.gguf" "mtp.safetensors" "draft_shortlist.bin" "mmproj-Inkling-2-Mini-Q8_0.gguf"

# 12–16 GB GPUs — PRISM v3 (All-12b or Arm B) + base GGUF (for dense Q8_0 weights & tokenizer) + DFlash 2
hf download degenmeowster/Inkling-2-Mini-Nib-Pack --local-dir models \
  --include "Inkling-2-Mini-NVFP4-All.gguf" "Inkling-2-Mini-PRISM-v3-All12b.prism_vq4" "Inkling-2-Mini-PRISM-v3-ArmB.prism_vq4"
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir models/dflash2

# 16 GB GPUs — ISTA-DASLab GSQ-RCO alternative (deep q8_0 + MTP)
hf download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF --local-dir models \
  --include "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
```

Or place/symlink the files manually in `models/` (or pass paths via CLI flags `-m`, `--prism-overlay`, `--mtp`, `--mmproj` or env vars `NIB_MODEL`, `INKLING_PRISM_OVERLAY`, `NIB_MMPROJ`):

| File | Precision | Size | Mean KLD | Target VRAM Tier |
|---|---|--:|--:|---|
| `models/Inkling-2-Mini-NVFP4-Mixed.gguf` | NVFP4 (`L0..19` MoE) + Q8_0 (`L20..23` MoE, attn, embd, head) | 16.42 GiB | `0.0033` | **24–48 GB** (native precision grid) |
| `models/Inkling-2-Mini-NVFP4-23.gguf` | NVFP4 (`L0..22` MoE) + Q8_0 (`L23` MoE, attn, embd, head) | 14.99 GiB | `0.00483` | **20 GB** (`-1.43 GiB`; unlocks 262K + MTP + Vision) |
| `models/Inkling-2-Mini-NVFP4-All.gguf` | NVFP4 (`L0..23` MoE) + Q8_0 (attn, embd, head) | 14.52 GiB | `0.00529` | **16 GB** (`-1.90 GiB`; up to 74K `q4_0` + Vision, no MTP) |
| `models/Inkling-2-Mini-PRISM-v3-All12b.prism_vq4` | PRISM v3 `24×12b` VQ4+LDLQ MoE overlay *(pairs with any base GGUF)* | 8.90 GiB *(10.53 GiB GPU total)* | `0.0285` *(vs. Mixed)* | **16 GB** (fits **262K `q8_0` KV + DFlash 2/DSpark** in `15.86–16.01 GiB`) |
| `models/Inkling-2-Mini-PRISM-v3-ArmB.prism_vq4` | PRISM v3 `24×10b/12b` VQ4+LDLQ MoE overlay *(pairs with any base GGUF)* | 7.95 GiB *(9.58 GiB GPU total)* | `0.0429` *(vs. Mixed)* | **12–16 GB** (fits **12 GB** resident or **16 GB** + 262K `q8_0` + DFlash 2 in `14.92 GiB`) |
| `models/Inkling-2-Mini-GSQ-RCO-{IQ3_S,IQ3_XXS,Q2_K_XL,IQ2_S}.gguf` | ISTA-DASLab GSQ-RCO (IQ2/IQ3/Q2_K MoE + K-quant/Q8_0 dense) | 10.64 / 9.88 / 9.12 / 8.36 GiB *(10.49 / 9.78 / 9.04 / 8.36 GiB in VRAM)* | — | **16 GB** (unlocks **106K–262K `q8_0` KV + DSpark / DFlash 2**) |
| `models/mtp.safetensors` | BF16 (repacked to SoA Q8_0 on load) | 606 MiB | — | **DSpark** 3-layer MTP drafter (`~687 MiB` VRAM) |
| `models/dflash2/` | BF16 (repacked to SoA Q8_0 on load) | 945 MiB | — | **DFlash 2** 5-layer parallel block drafter (`~549 MiB` VRAM, auto-detected by `--mtp`) |
| `models/draft_shortlist.bin` | int32 vocab map (32,834 rows) | 256 KiB | — | Included in repo; used by DSpark (`mtp.safetensors`) |
| `models/mmproj-Inkling-2-Mini-Q8_0.gguf` | Q8_0 + F16/F32 | 330 MiB | — | Optional 23-layer Vision Encoder |

> **Why three NVFP4 tiers + PRISM v3 + GSQ-RCO?** Thinking Machines trained and released `Inkling-2-Mini` natively with layers `0..19` MoE experts in NVFP4 and layers `20..23` in MXFP8. `NVFP4-Mixed` matches that native grid for 24 GB+ GPUs, while `NVFP4-23` and `NVFP4-All` extend NVFP4 into `L20..23` at minimal KLD cost (`0.00483` / `0.00529`). For **12–16 GB GPUs** that want **deep `q8_0` KV context (up to 262K) AND speculative decoding**, **PRISM v3 (`VQ4 + LDLQ`)** overlays drop total GPU weights to `9.58–10.53 GiB` while keeping Q8_0 dense attention/embeddings intact (and optionally offloading cold experts to CPU RAM via `--prism-vram-experts`), and ISTA-DASLab's GSQ-RCO GGUFs offer a single-file 2–3 bit alternative (`8.36–10.49 GiB`).

---

## Usage

### 1. Start the OpenAI API Server & Web UI
```bash
# 24–48 GB GPUs (RX 7900 XTX, R9700, W7900): NVFP4-Mixed + 262K Q8_0 + MTP + 4K Vision
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
./build/nib serve \
  -m models/Inkling-2-Mini-NVFP4-Mixed.gguf \
  --mtp models/mtp.safetensors \
  --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --slots 4 -c 262848 --kv-type q8_0 --sparse-pages 224 \
  --host 127.0.0.1 --port 4444

# 20 GB GPUs (RX 7900 XT): NVFP4-23 + full 262K Q4_1 + MTP + 4K Vision (--cpu-embd auto-on)
./build/nib serve \
  -m models/Inkling-2-Mini-NVFP4-23.gguf \
  --mtp models/mtp.safetensors \
  --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --slots 1 -c 262848 --kv-type q4_1 --sparse-pages 224 \
  --host 127.0.0.1 --port 4444

# 16 GB GPUs: PRISM v3 All-12b + 262K Q8_0 + DFlash 2 (~15.86 GiB VRAM; Arm B fits in ~14.92 GiB)
./build/nib serve \
  -m models/Inkling-2-Mini-NVFP4-All.gguf \
  --prism-overlay models/Inkling-2-Mini-PRISM-v3-All12b.prism_vq4 \
  --mtp models/dflash2 \
  --no-vision --slots 1 -c 262848 --kv-type q8_0 --sparse-pages 224 --ubatch 1024 \
  --host 127.0.0.1 --port 4444

# 12 GB GPUs: PRISM v3 Arm B (9.58 GiB weights; add --prism-vram-experts 96 for hybrid GPU+CPU)
./build/nib serve \
  -m models/Inkling-2-Mini-NVFP4-All.gguf \
  --prism-overlay models/Inkling-2-Mini-PRISM-v3-ArmB.prism_vq4 \
  --no-vision --slots 1 -c 65536 --kv-type q4_1 --sparse-pages 224 --cpu-embd \
  --host 127.0.0.1 --port 4444

# 16 GB RDNA4 (RX 9070 XT): GSQ-RCO-IQ3_S + 114K q8_0 KV + DFlash 2 + FP8 WMMA prefill (100% VRAM)
./build/nib serve \
  -m models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --mtp models/dflash2 \
  --no-vision --slots 1 -c 114688 --kv-type q8_0 --sparse-pages 224 \
  --fp8-prefill --ubatch 1024 \
  --host 127.0.0.1 --port 4444

# 16 GB GPUs (NVFP4-All): up to 64K–72K solo or 48K @ 4 slots (no MTP)
./build/nib serve \
  -m models/Inkling-2-Mini-NVFP4-All.gguf \
  --slots 1 -c 65536 --kv-type q4_0 --sparse-pages 224 --cpu-embd \
  --host 127.0.0.1 --port 4444
```
Open **http://127.0.0.1:4444/** for the built-in Web UI, or connect any OpenAI-compatible client to `http://127.0.0.1:4444/v1`.

#### Host-RAM prompt cache (`--cache-ram`, experimental)
Each slot keeps its last conversation's KV in VRAM, so with more concurrent conversations than `--slots` the older ones get overwritten and must be prefilled from scratch on their next turn. `--cache-ram <MiB>` (default `0` = off) copies a slot's cached conversation to host RAM right before it would be overwritten (KV of the 8 Global layers + SWA rings + short-conv state), and restores it into any free slot when a later request continues that conversation, so only the new turn is prefilled.

- **Size per conversation**: `~17 KiB/token` (`q8_0`) / `~10 KiB/token` (`q4_1`) / `~9 KiB/token` (`q4_0`), plus up to `~89 MiB` (`q8_0`; `~50 MiB` `q4_0`) of SWA/short-conv state (only the last `1024` positions of each SWA ring, independent of `--ubatch`), twice when the entry also carries its prompt-end state. Example: an `8K`-token `q8_0` conversation takes `~225 MiB` (`~314 MiB` with the prompt-end state), so `--cache-ram 16384` holds `~50-70` of them. LRU eviction within the budget. The budget has to hold every conversation that will be continued (active conversations x size per conversation): an entry evicted before its next turn restores nothing, while its offload has already been paid.
- **Prompt-end checkpoints**: with `--cache-ram`, every slot (not only slot 0) also keeps a host copy of its SWA/short-conv state at the end of each prompt (`>= 512` tokens), up to `~89 MiB` (`q8_0`) of page-locked (pinned) RAM per slot, outside the budget. Copying it costs one synchronous D2H per prompt that stalls every slot (`checkpoint_save_ms_avg` in `/health`). A slot rewinds to it in place when the next request diverges after the prompt — typically a chat client that does not send back the previous turn's reasoning — and the checkpoint is stored with the conversation on offload, so a host entry matches with **or** without the reasoning (`prompt_end_hits`); only the previous answer and the new message are prefilled.
- `--cache-ram-min-tokens <N>` (default `512`): shorter prefixes are not offloaded, and a host restore must beat the best VRAM hit by at least `N` tokens.
- Offload/restore copies run on the scheduler thread, so they briefly stall the other slots' decode. They are packed by one kernel into a `32 MiB` VRAM staging buffer and moved with one DMA per window (plus `64 MiB` of pinned bounce buffers), instead of hundreds of small strided copies. **Incremental offload**: after a restore, the conversation's Global KV rows stay in RAM as the slot's *shadow* (counted in the budget), so when the conversation is evicted again only the rows added since then are copied (stored in `1024`-position chunks). A host entry also carries the slot's drafter state at its end and at its prompt end (`~22 MiB` each with `--draft-ctx 8192`, counted against the budget), and every slot's prompt-end checkpoint keeps its drafter state, so a restored or rewound turn keeps decoding with MTP (`mtp_restores` in `/health`).
- `/health` reports `host_cache` (`entries`, `used_mib`, `shadow_mib`, `offloads`, `incremental_offloads`, `offload_ms_avg`, `restore_ms_avg`, `hits`, `prompt_end_hits`, `hit_tokens`, `mtp_restores`, `evictions`, `failures`, `checkpoint_mib`, `checkpoint_saves`, `checkpoint_save_ms_avg`, `checkpoint_rewinds`); `POST /api/reset-kv` also clears it. `selftest` checks that a restored slot (full snapshot, in-place rewind and restore at the prompt end, incremental re-offload) continues bit-exactly like a cold prefill (pass `--slots 2` to also cover cross-slot restores).
- Benchmark: `scripts/cache_ram_bench.sh` starts the server for every slot count with and without `--cache-ram`, runs the scenarios of `scripts/cache_ram_bench.py` (evictions and restores, concurrent rounds, decode-time cost, throughput vs concurrency) and writes a Markdown report; the RX 7900 XT results are in `docs/rx7900xt/cache_ram_2026-12-03/`.

### 2. CLI Generation (with DSpark MTP)
```bash
./build/nib gen \
  -m models/Inkling-2-Mini-NVFP4-Mixed.gguf \
  --mtp models/mtp.safetensors \
  --prompt-file tests/prompts/coding.txt \
  -n 512 -c 262848 --kv-type q8_0 --sparse-pages 224
```

### 3. Vision Inference
```bash
./build/nib vision \
  -m models/Inkling-2-Mini-NVFP4-Mixed.gguf \
  --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --image tests/test_vision_card.png \
  --prompt "Describe this image in detail."
```

### 4. Built-in Microbenchmarks, Self-Test & GPU Simulator
```bash
./build/nib bench -m models/Inkling-2-Mini-NVFP4-Mixed.gguf -d 0,8192,32768 -p 512 -n 128 --sparse-pages 224
./build/nib selftest -m models/Inkling-2-Mini-NVFP4-Mixed.gguf --mtp models/mtp.safetensors --sparse-pages 224 --bench-mtp
./scripts/sim_gpu.sh 7900xt ./build/nib selftest -m models/Inkling-2-Mini-NVFP4-Mixed.gguf --mtp models/mtp.safetensors -c 131072 --kv-type q4_1 --sparse-pages 224
```

---

## Repository Layout

```text
nib/
├── CMakeLists.txt           # Zero-dependency CMake + hipcc build (RDNA3 & RDNA4)
├── LICENSE                  # Apache-2.0
├── README.md
├── docs/                    # Logo, BetterBench, gBench, rx7900xtx/, rx7900xt/, rx9070xt/, rx7800xt/, rx9060xt/
├── include/                 # Engine, arch abstractions (nib_arch.h), sparse-global, MTP headers
├── models/                  # draft_shortlist.bin (large weights gitignored)
├── scripts/
│   ├── sim_gpu.sh           # RDNA3 & RDNA4 multi-GPU VRAM/CU simulator wrapper
│   ├── sim_gpu_shim.c       # LD_PRELOAD HIP property & VRAM-cap shim
│   └── spill_audit.sh       # Automated SGPR/VGPR/private-segment & stub audit
├── src/                     # C++17 host runtime, HTTP server/UI, RDNA3/RDNA4 HIP kernels
├── tests/                   # Parity prompts, vision fixture, & test_rdna_kernels.hip suite
└── third_party/
    └── stb_image.h          # Single-header image decoder for vision
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
