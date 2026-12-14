# Weight-Layout Proposal — Decode & Prefill Speedup Path

**Status:** Static analysis document — **no experiments run, no code changed**
**Branch / version at time of writing:** `opt-moe-iq-lds-rdna3` · v0.5.2 · commit `0d716b9` (clean working tree)
**Scope:** Weight-path (MoE expert) speed — NVFP4 (`Mixed` / `23` / `All`) vs. GSQ-RCO (`IQ3_S` / `IQ3_XXS` / `Q2_K_XL` / `IQ2_S`). KV cache is treated as the capacity lever it is, not as a load-timeable artifact.

> **Addendum (2026-12-14, same branch).** Tests 0/1 and Area #1 are now **done**, on a confirmed **RX 7900 XT (gfx1100)**. The ~4,200 t/s pp512 anchor is the RDNA3 FP16-WMMA ceiling; the 5K+ figures are RDNA4 `--fp8-prefill` (open question #4 resolved). Landed: commit `0d716b9` (IQ MoE prefill warp grid, +3.0–4.1 % pp @512) and `01527fb` (IQ3_S decode down-kernel LDS staging removal, **tg64 88.3 → 104.3 t/s, +18 %**, bit-identical, selftest parity byte-identical). Roofline follow-up: `moe_iq_gate_up_situ_kernel` is ~90 % weight streaming (load-only calibration build 46 µs vs 51 µs full, ~400 GB/s effective), and instruction-level tuning — vectorized u64/u32 loads, LDS-staged grid LUT, non-temporal `slc dlc` hints, sched_barriers, unroll, `launch_bounds(128,2)` — measured flat (all within noise, reverted). The remaining IQ3_S-vs-NVFP4 decode gap needs a **value-preserving decode sub-layout** (qs+sign interleaved into 4 B chunks so rows are 128 B-aligned b128-streamable; +~33 % of p0 ≈ +1 GiB VRAM on IQ3_S-Mini) — this is a repack of the same bits, not the dual-plane E4M3 pre-conversion §7 still correctly rejects.

> **How to read this document.** Every number marked `[published]` is a *published historical measurement* (RX 7900 XTX / 9070 XT-class RDNA 3/4 hardware, specific build/flags). Treat these as **direction-of-magnitude evidence, not ground truth** for the local setup. Verified facts are marked `[verified: repo line]`. The user has never seen anything faster than **~4,200 t/s** prefill on their current setup — that is the honest anchor and the thing this proposal must respect.

---

## 0. The premise — and why it should not be trusted

Working premise:

> "NVFP4 is the faster in decode, IQ3_S is faster in prefill."

Two corrections, both from static analysis + the repo's own published tables:

1. **On the measured RDNA 4 silicon the tables report, NVFP4 is equal or slightly faster in *both* decode baseline and peak prefill.** Published RX 9070 XT (`gfx1201`, FP8 WMMA, `--ubatch 1024`) tables: decode baseline `98.0` (NVFP4-All) vs `95.3` (IQ3_S) tok/s; peak prefill `5,981` (NVFP4-All) vs `5,221` (IQ3_S) tok/s @20K, `5,780` vs `4,768` tok/s @deep. NVFP4-All looks slower *with MTP* only because it cannot fit DSpark/DFlash 2 in 16 GB (OOM at startup) — a **capacity artifact, not a prefill win**.
2. **Published ~5,000–5,981 tok/s prefill numbers are not reachable on this machine's setup.** Historical RDNA 3/4 per-GPU notes show `pp512` in the `2,365–4,450 tok/s` range (RX 7800 XT: `3,200→2,365`; RX 9060 XT: `2,425→2,243` + `2,852` `pp512` d0; RX 9070 XT v0.2.1 `pp512`: `4,044–4,450`). The user has never seen anything faster than **~4,200 t/s** — consistent with RDNA 3-class `pp512` pipelined-FP16 prefill on 16 GB. **That is the honest reference point.** Any table above `4,200 tok/s` is (a) RDNA 4 FP8 prefill (`--fp8-prefill`), (b) RX 7900 XTX-class hardware, or (c) an aspirational projection — not a target for this setup.

**Conclusion:** the strategy is *not* "pick the faster-prefill quant". It is **measure the local bottleneck, fix the limiting stage, re-measure**.

---

## 1. Verified static recap (what the repo already does)

### 1.1 Load-time GPU conversion — exists and is exact

Every MoE weight path already does what this proposal assumes ("convert weights during loading to VRAM, conversion runs on GPU"):

| Path | Conversion (GPU, one-time at load) | File |
|---|---|---|
| Q8_0 dense (attn / embd / head) | `stage_and_repack_q8` → `repack_q8_0_to_soa` (or `repack_dense_to_soa_q8` for BF16 / Q4_K / Q5_K / Q6_K / IQ4_XS → Q8_0 SoA) | `src/gguf_loader.cpp:484–513`, `src/repack_soa.hip` |
| NVFP4 MoE (pre-baked GGUF) | H2D staging copy of the whole tensor, then `repack_nvfp4_to_soa` (splits 4 B UE4M3 header + 32 B nibble payload into 16 B-aligned SoA: `qs[K/2]`, `scales[K/16]`, + per-expert `scale2` F32) | `src/gguf_loader.cpp:518–536`, `src/repack_soa.hip:84–110` |
| IQ3_S family MoE | `stage_and_repack_iq` — H2D staging copy, then `repack_iq_experts_to_soa` (splits into `p0` = qs+signs [96 B], `p1` = qh+scales [12 B], `d` = fp16, `exp_amax`) | `src/gguf_loader.cpp:535–549,1044–1052`, `src/repack_iq.hip:258–350` |
| PRISM v3 VQ4 overlay | GPU load of overlay planes; optional CPU cold-expert offload (`--prism-vram-experts`) | `src/prism_cpu_moe.cpp`, `src/gguf_loader.cpp:1000–1010` |

Architectural facts `[verified: repo line]`:

- **One-time ~50–100 dispatches** (~382 MiB staging buffer = largest 3D MoE tensor, `src/gguf_loader.cpp:779–793`), followed by `hipStreamSynchronize`. Runs in ~50–200 ms one-time cost — **not the bottleneck; does not need redesigning**.
- **Conversion is provably exact:** `verify_nvfp4_repack` / `verify_q8_0_repack` run at load and must report `max_abs_err = 0.0` (`src/gguf_loader.cpp:1128–1136`, `src/repack_soa.hip:314–404`).
- **The layout, not the conversion, is the lever.**

### 1.2 Bytes per weight (in-VRAM, after repack)

| Plane | Structure | B/weight | Source |
|---|---|---|---|
| NVFP4 SoA | `qs[K/2]` + `scales[K/16]` (+ per-expert `scale2` F32) | **0.5625** | `src/repack_soa.hip:84–110` |
| Q8_0 dense SoA | `qs` int8 + `d` half/4-per-32 | **1.0625** | `src/repack_soa.hip` |
| IQ3_S SoA | `p0`=96 B + `p1`=12 B + `d`=2 B per 256 w | **0.430** | `src/repack_iq.hip:258–268`, `include/iq_dequant_device.h:251–268` |
| PRISM v3 VQ4 overlay (10b) | 2.625 bpw | **0.328** | `src/kernels_prism_vq4.hip` |
| PRISM v3 VQ4 overlay (12b) | 3.125 bpw | **0.391** | same |

Absolute MoE footprint (static estimate): gate_up `128 × 2304 × 2304`, down `128 × 2304 × 1152` per layer → **~1.02 G weights/layer**; **~13.7 GiB over 24 layers** (matches the published `13.98 GiB` in VRAM for NVFP4-All with `--cpu-embd` on RX 9070 XT `[published]`).

### 1.3 Decode = bandwidth-bound, top-8 of 128 experts per step

- **NVFP4 decode** ships a whole A/B ladder reading the same plane: `moe_ship_fused`/`ship192`, `moe_fdot2_*`, `moe_gu/dn_v3`, `moe_fused_v3`, fused-v2 default (`src/engine.cpp:2394–2460`; fused-v2/ship/v3 launchers in `src/kernels_decode_fused.hip:2643+`, `src/kernels_gemv_soa.hip:1029+`, `src/kernels_moe_v3.hip:1347+`). Shared characteristics: 128-bit non-temporal `ld_nt_b128`, `nvfp4_hbytes` LUT (`v_perm_b32` per 4 elems, magnitude stored at 2× size), `v_fma_mix_f32`, SITU-fused gate_up, constant-fold `power()` (`src/kernels_gemv_soa.hip:418–496`).
- **IQ3_S decode** ships one kernel pair: `moe_iq_gate_up_situ_kernel` / `moe_iq_down_wsum_kernel` (`src/kernels_moe_iq.hip:114,206` + launcher at `src/kernels_moe_iq.hip:1529–1552`), **no A/B variants**, generic `T::dequant8` (grid lookups + `unpack_u32x2_signs` + odd-scale LUT per 8 elems, `include/iq_dequant_device.h:251–269`).
- **Decode is limited by ALU / kernel-quality, not by plane bytes.** IQ3_S's plane is 32% lighter; NVFP4 decode still wins measured, because of more shipped variants and a tighter unpack path.

### 1.4 Prefill = compute-bound grouped WMMA (both paths read the same SoA)

| Path | Read pattern | ALU / 16 elems | File |
|---|---|---|---|
| NVFP4 FP16 (RDNA 3) | `sload_2l` = 1×`v4i` (32 w) + 2 B scale per 32-w subgroup, `SUPER=4/3` | ~10 ops (perm + hmul2 + xor) | `src/kernels_wmma_prefill.hip:177–252` |
| NVFP4 FP8 (RDNA 4) | Same SoA → in-register 4-bit→E4M3 via per-CTA 1 KB LDS table; `scale2[e] * FOLD` epilogue | minimal per-element ops | `src/kernels_wmma_fp8_rdna4.hip:682,746` |
| IQ3_S FP16 (RDNA 3) | `SUPER=4`, 3 coalesced `v4i` + 1 `d` per 2-lane group per 256-w super-block (3.3× fewer loads) | ~12 ops (grid lookup + signs pack + odd-scale) | `src/kernels_moe_iq.hip:846–922` |
| IQ3_S FP8 (RDNA 4) | Grouped FP8 WMMA + `exp_amax` (computed at load by `compute_iq_expert_amax_kernel`) | minimal | `src/kernels_wmma_fp8_iq_rdna4.hip:480–520` |

**FP8 prefill is deliberately in-register, not a pre-converted plane** (see §7).

### 1.5 KV cache — capacity lever, not a speed lever (cannot be load-converted)

- KV is **written on the fly** (`store_kv_quantized`, `src/kernels_core.hip`); `--kv-type` (`q8_0`/`q4_1`/`q4_0`) is set once at `init` (`src/main.cpp:1766–1774`); no runtime KV repack exists. The load-time GPU bit does not apply to KV.
- Head-major `[N_HEAD_KV, cap, HEAD_DIM]` qs + `[N_HEAD_KV, cap, 4]` d halves (`include/inkling_engine.h:156–174`). Per token: `q8_0` = 136 B/head (128 B qs + 8 B 4×half d); `q4_0` = 72 B/head; `q4_1` = 80 B/head.
- SWA slots ring at `swa_cap = 1536`; global slots (phys 5/11/17/23 + loop-mapped) cap at `max_ctx` (e.g. 262,144) (`src/engine.cpp:425–453`). Sparse Quest adds centroid-damped pages: `--sparse-pages 224` metadata ~258 B/page/head (Q8) or ~130 B/page/head (Q4) (`include/sparse_global.h:184–189`), letting decode FA skip distant pages.
- **Weight plane choice → KV context.** Published: NVFP4-All (`13.98 GiB` in VRAM, `--cpu-embd`) caps at `q4_1` 45,056 / `q8_0` 32,768; GSQ-RCO IQ3_S (`10.49 GiB`) reaches `q8_0` 147,456. Roughly **2 GiB of weight savings → +32K–40K q8_0 tokens**. This is the largest layout-level capacity lever.

---

## 2. The proposal (one line)

> **Do not add a new plane.** Keep a single, GPU-repacked SoA per tensor; spend the engineering on the IQ3_S decode kernels (ship-quality, A/B variants, fused gate_up/down) and on verifying the local bottleneck stage first. Pick the plane by capacity need; let kernels unlock it.

---

## 3. Areas of interest (ranked)

| # | Area | Static evidence | Expected payoff |
|---|------|-------------------|-------------------|
| **1** | **IQ3_S decode kernels** (`src/kernels_moe_iq.hip`) | Only generic pipeline in the codebase; ships one kernel pair, no A/B variants; `dequant8` does grid lookups + `unpack_u32x2_signs` + odd-scale LUT per 8 elems; `dot4_acc` generic | Biggest unclaimed win; directly attacks the decode gap (plane-vs-kernel mismatch). Zero extra bytes, zero extra VRAM. |
| **2** | **Local prefill bottleneck stage** on the current setup | User sees ~4,200 t/s; published `pp512` figures imply RDNA 3/RDNA 4-class pp512 ≈ 2,365–4,450. Published ~5,200–5,981 t/s are RDNA 4 FP8 (`--fp8-prefill --ubatch 1024`) or 24–32 GB class. | Measure first; route optimizations (TM=32/64/128, 8-warp dense WMMA, FP16 vs FP8 path gating) to the actual limiting stage. |
| **3** | **Prefill/decode parity gates** (`nib selftest` Gates A–G) | Selftest runs sampler chi-square + batch tests + solo MTP + multi-slot MTP + `--fp8-prefill` FP16-vs-FP8 gate (`src/main.cpp:675–696`) | Must stay green while any kernel work lands; parity gates are the safety net for \"no quality loss\" claims. |
| **4** | **KV capacity ↔ weight plane** (the capacity lever) | IQ3_S (`10.49 GiB`) vs NVFP4-All (`13.98 GiB`): ~2 GiB weight savings → ~+32K–40K q8_0 tokens. `--sparse-pages 224` lets FA skip distant pages (largest decode-path lever). | Choose plane by need; sparse-pages metadata is orthogonal and stays. |
| **5** | **PRISM v3 VQ4 overlay path** (16 GB-class) | Already ships tuned kernels (`src/kernels_prism_vq4.hip`); 0.328–0.391 B/w; optional CPU cold-expert offload | The right \"third option\" if 16 GB capacity is the only constraint; verify its numbers first. |
| **6** | **MTP fit on 16 GB** | Only GSQ-RCO/NVFP4-23+IQ3_S-class unlocks DSpark/DFlash 2 within 16 GB; NVFP4-All OOMs | Capacity story, not throughput; verify with selftest MTP gates once IQ3_S decode lands. |
| **7** | **Dense Q8_0 attn path** | `1.0625 B/w`; `kernels_step7h_fused.hip` / `step7i_fused` fused RMSNorm+QKV | Minor; already fused and coalesced. Ignore unless local trace shows otherwise. |
| **8** | **`--fp8-prefill` / `--ubatch 1024` gating** | Default `FP8_PREFILL_MOE` only when `rdna4_fp8_prefill_supported()` (`src/engine.cpp:2539–2564`); `n_tokens > fp8_min_m` (default `INKLING_FP8_MIN_M`) | If user is on RDNA 3, this does not apply; on RDNA 4 it is the single largest prefill lever. Confirm GPU arch first. |
| **9** | **Load-time conversion** | Exists, one-time, exact (§1.1) | Do nothing; keep selftests green. |

**Explicitly NOT an area of interest:** adding a second GPU-side plane (dual-plane). See §7.

---

## 4. Tests to run first (concrete, in order)

> **Do nothing until the target GPU is free and confirmed** — all tests below are gated on `nib_kernel_test` and selftest before any kernel work. GPUs are busy in the current setup, so nothing here is run in this document.

### Test 0 — Inventory & baseline (Gates: build, spill audit, kernel suite)

| # | Command | Purpose |
|---|---------|---------|
| 0.1 | `cmake --build build -j$(nproc)` (confirm build is current for the target `GPU_TARGET`) | Ensure kernels are freshly built; stale objects poison A/B gates. |
| 0.2 | `./scripts/spill_audit.sh` | 0 spills / 0 stubs across all objects; the first gate if any `.hip` file was touched. |
| 0.3 | `./build/nib_kernel_test` | Standalone RDNA 3 & RDNA 4 kernel suite; must pass before any kernel work lands. |
| 0.4 | `./build/nib selftest -m <gguf> --sparse-pages 224` (plus `--mtp models/mtp.safetensors` when MTP is in scope) | Gates A–G: prefill/decode parity, sampler chi-square/batch, solo MTP, multi-slot speculative decoding. **Must pass bit-exact before/after any kernel change.** |

### Test 1 — Local baseline bench (the honest reference)

| # | Command | Purpose |
|---|---------|---------|
| 1.1 | `./build/nib bench -m models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf -d 0,8192,32768 -p 512 -n 128 --sparse-pages 224` | pp512 / tg128 at d=0, 8K, 32K — compares against the user's ~4,200 t/s experience. |
| 1.2 | same command with `-p 1024` (i.e. pp1024) and `--ubatch 1024` | pp1024 comparison; confirms TM=128 tier; user's ~4,200 t/s should be within a few % of RX 7800/9070 XT pp512-class numbers. |
| 1.3 | same set for `NVFP4-All` (or the local `NVFP4-Mixed`/`NVFP4-23`) | Baseline NVFP4 decode/prefill on this device — establishes the A/B control. |
| 1.4 | (RDNA 4 only) `--fp8-prefill --ubatch 1024` on both quants | The single largest prefill lever; confirms whether this surface is reachable on the current device. |

**Do not skip 1.1/1.3.** The user's \"never faster than ~4,200 t/s\" is the single most important fact in this proposal — it anchors what to optimize and how much headroom exists. Any claim of a \"prefill win\" above this must be measured, not extrapolated.

### Test 2 — Fidelity gates

| # | Command | Purpose |
|---|---------|---------|
| 2.1 | `./build/nib ppl -m <gguf> -t <token_ids.txt> [--sparse-pages 224]` | WikiText-2-class KLD vs `Q8_0` reference; confirms fidelity is within noise before any optimization. |
| 2.2 | `nib selftest --fp8-prefill` (RDNA 4 only) | Enforces ubatch-sized FP8-vs-FP16 prefill parity; ensures FP8 gating works. |

### Test 3 — Roofline / trace (only after 0, 1, 2 are green)

| # | Command | Purpose |
|---|---------|---------|
| 3.1 | `HIP_VISIBLE_DEVICES=<dev> ./build/nib bench -m <gguf> -d 0 -p 8192 ...` with `hipv`/`rocprof` profiling (or the repo's existing trace flow) | Confirm the local bottleneck stage: MoE pair vs attention vs dense Q8 WMMA vs sampler. Historical trace (RX 7900 XT, IQ checkpoint) puts the IQ MoE pair at ~47% of prefill — `iq_moe_gate_up_wmma_kernel` ~31.9% + `iq_moe_down_wmma_kernel` ~15.1%. |
| 3.2 | Manual attribution from the trace table | Establishes where the ~8% headroom is concentrated. |

### Test 4 — Optional full-stack (only after kernel work)

| # | Command | Purpose |
|---|---------|---------|
| 4.1 | BetterBench `0.6.1` via `./build/nib serve` (external tool, not in repo) | End-to-end 4-category corpus; only meaningful once Test 0–3 are green. |

---

## 5. What to start with first (the decision sequence)

1. **Baseline bench (Test 1)** — establish the local pp512 and tg128 numbers for both NVFP4-All and IQ3_S. **This is the first test to run, the first gate, and the anchor for every later decision.**
2. **Selftest gates (Test 0.4)** — pre-existing parity must hold; do not proceed if selftest fails. (Only the bench/parity gates, not full sampler chi-square, before a first kernel change; that is heavier.)
3. **IQ3_S decode kernel tuning (Area #1)** — mirror the NVFP4 shipped-variant ladder (fused SITU gate_up/down, 128-bit non-temporal loads, constant-fold `power`, A/B variants behind the same dispatch flags). Only touch this after Test 1 shows the decode path is actually the local bottleneck.
4. **Prefill optimization route (Area #2)** — after the baseline is in hand, pick the next bottleneck (MoE pair vs dense WMMA vs FA) and apply the proven `TM=32/64/128` + `--ubatch 1024` pipelining lever (documented in `docs/rx7900xt/moe_iq_lds_2026-11-30/NOTES.md`: +3–4.1% prefill at `--ubatch 512`, +0.8–1.0% at `--ubatch 1024`). **Do not** pre-convert or dual-plane (see §7).
5. **Fidelity gates (Test 2)** — verify KLD / PPL did not regress after each step.
6. **BetterBench / full MTP selftest (Test 4)** — only after 1–3 are green, and only if the 16 GB capacity target is still the limiting factor.

**Explicit ordering rule:** never start kernel work before the baseline bench is green.

---

## 6. Areas of influence — what the load-time GPU bit buys (and does not)

`[verified: repo line]`

| Benefit | Realised? |
|---|---|
| Weight conversion on GPU at load (not at runtime) | ✅ `src/gguf_loader.cpp:420–560`, `src/repack_soa.hip`, `src/repack_iq.hip` |
| Exactness selftest (`0.0` max err) | ✅ `src/gguf_loader.cpp:1128–1136` |
| Top-8 expert reads per step, bandwidth-bound | ✅ `src/kernels_gemv_soa.hip` / `src/kernels_moe_iq.hip` |
| Prefill reads the same SoA (no second plane) | ✅ `src/kernels_wmma_prefill.hip`, `src/kernels_moe_iq.hip`, `src/kernels_wmma_fp8_rdna4.hip` |
| Sparse Quest metadata (~258 B/page/head, Q8) for deep-context skip | ✅ `include/sparse_global.h:184–189`, `src/kernels_sparse_global.hip` |
| MTP compatibility (only in IQ3_S class, on 16 GB) | ✅ via capacity |
| Pre-converted E4M3 prefill plane at load | ❌ **Rejected** — see §7 |
| KV-cache load-time repack | ❌ KV is runtime-written; nothing to repack. Correct as-is. |

---

## 7. What NOT to do (static rejections)

| Candidate | Verdict | Static reason |
|---|---|---|
| **Dual-plane: 4-bit decode SoA + pre-converted E4M3 prefill plane** (both built on GPU at load) | ❌ | Pre-converted E4M3 plane ≈ 1.031 B/w × ~1.02 G weights/layer ≈ **+1.05 GB/layer × 24 layers ≈ +25 GiB** — roughly 2× the current weights footprint. Physically impossible on 16 GB (already 13.98–22 GiB budgets) and on 24 GB at 262K q8_0 (22.18 GiB total weights+KV). This is exactly why FP8 prefill is **in-register** (`src/kernels_wmma_fp8_rdna4.hip:682,746`) — do not add a plane. |
| **Pre-dequantize whole weights to FP16 / E4M3 at load** | ❌ | 2 B/w (>28 GiB) / 1.06 B/w (>25 GiB) — both over 16 GB and 24 GB at 262K q8_0. |
| **Re-quantize IQ3_S → NVFP4-style 4-bit SoA at load (GPU)** | ❌ | Destroys GSQ-RCO precision signal; 0.5625 B/w > 0.430 B/w (strictly worse); it is a re-quantization, not a layout change. |
| **Runtime KV-cache repack / load-time KV conversion** | ❌ | KV is written on the fly per token (`store_kv_quantized`); nothing to repack at load. Keep `--kv-type` as-is. |
| **Pre-convert Q8_0 dense to E4M3 for prefill** | ⚪ Not worth it | Dense is ~0.5 GiB total; even doubling would free noise against IQ3_S savings. |
| **Pre-dequantize attention/embed to FP16 for prefill** | ⚪ Not worth it | Same reason; already Q8_0 SoA with 128-bit alignment pattern. |

---

## 8. Success criteria (what \"done\" would look like)

- **Test 0–2 green** before any kernel work: build, spill audit, `nib_kernel_test` (0 spills, 0 stubs), selftest Gates A–G, parity in 1ubatch FP8-vs-FP16 (RDNA 4 only).
- **Local pp512/pp1024 baseline established** on both NVFP4-All and IQ3_S, recorded as the honest anchor.
- **IQ3_S decode path** approaches NVFP4 ship-quality (fused SITU, 128-bit non-temporal loads, constant-fold `power`, A/B variants) — **target ≥ +10% tg128 over the current generic IQ path**, parity unchanged.
- **Prefill route** (TM=32/64/128 pipelining, `--ubatch 1024`, if RDNA 4: `--fp8-prefill`): **target +15–25% pp512/1024**, parity unchanged, KLD/PPL unchanged.
- **Fidelity/parity gates** green at every step (`nib selftest` Gate A–G, `nib ppl` KLD within noise).
- **No VRAM regression**: 16 GB capacity target (73,728 q4_0 / 45,056 q4_1 / 106,496 q8_0 with IQ3_S + DSpark) must hold at the end. If the reward is ~5K t/s prefill but only by losing 16K tokens of q8_0 context, do not ship it.

---

## 9. Open questions & unverified gaps (honest)

1. **FP8 prefill in-register conversion details** — only partially verified in `src/kernels_wmma_fp8_rdna4.hip` and `src/kernels_wmma_fp8_iq_rdna4.hip`. The E4M3 conversion points (UE4M3 → FP8 E4M3 scale per 16 weights) are not fully read; treat this as \"partially verified\".
2. **External `repack_nvfp4.cpp`** — not in repo; the NVFP4 GGUF tiers (Mixed / 23 / All) are produced by an external tool; the exact packing contract of that tool is not in repo. The repack-on-GPU path is verified; the on-disk format is assumed.
3. **Exact FA v2/v3/v4 launch grid constants** — grids are read from `src/engine.cpp` at dispatch; static constants are not fully pinned. Sparse metadata (~258 B/page/head Q8 or ~130 B/page/head Q4) is verified in `include/sparse_global.h:184–189`.
4. **The user's exact GPU and arch** — not yet confirmed; the ~4,200 t/s ceiling needs to be mapped against the actual device (RX 7800 XT / 9060 XT / 9070 XT / 7900 XT / 7900 XTX) before any of the above is executed.
5. **Exact `INKLING_FP8_MIN_M` default** — defaults of FP8 prefill gating are in `src/engine.hpp:128–134`; the exact default and CLI override behavior should be read before any FP8 configuration decision.

---

## 10. Provenance

- Verified `[line]` sources: `src/gguf_loader.cpp:420–560` (load-time GPU conversion), `src/repack_soa.hip:84–110` (NVFP4 repack), `src/repack_iq.hip:258–350` (IQ3_S repack + `exp_amax`), `src/kernels_gemv_soa.hip:418–496` (NVFP4 decode), `src/kernels_moe_iq.hip:114,206,1529–1552,846–922` (IQ decode + prefill), `src/kernels_wmma_prefill.hip:177–252` (NVFP4 FP16 prefill), `src/kernels_wmma_fp8_rdna4.hip:682,746` (NVFP4 FP8 prefill), `src/kernels_wmma_fp8_iq_rdna4.hip:480–520` (IQ FP8 prefill), `src/engine.cpp:2394–2460,2539–2564,425–453` (decode dispatch + FP8 gating + KV allocation), `include/iq_dequant_device.h:251–269` (IQ dequant), `include/inkling_engine.h:156–174` (KV layout), `include/sparse_global.h:184–189` (sparse metadata), `src/main.cpp:675–696,1766–1774` (`--kv-type`, FP8 gate).
- Published `[published]` numbers: `docs/rx9070xt/README.md` (v0.4.0, RX 9070 XT, `--fp8-prefill --ubatch 1024`); `docs/rx7800xt/README.md` (RX 7800 XT, pp512 2,365–3,200); `docs/rx9060xt/README.md` (RX 9060 XT, pp512 2,425–2,852 d0); `docs/rx7900xt/moe_iq_lds_2026-11-30/NOTES.md` (IQ MoE prefill warp grid, +3.0–4.1% at `--ubatch 512`).

---

*End of proposal document. No code changes, no tests run.*
