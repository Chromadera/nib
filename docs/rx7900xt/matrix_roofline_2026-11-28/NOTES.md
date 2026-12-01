# RX 7900 XT — prefill GEMM fragment tiling on WMMA: rationale, measurement, result

Measurement record for the launch-configuration change in `src/kernels_wmma_prefill.hip`: the two
big prefill GEMM families get a warp grid with fewer fragment loads per matrix instruction, the
fused QKV3 GEMM gets the same `128x128` tier the other projections use, and four
`sched_barrier(0)` calls come out of the prefill fragment loops. Measured on the v0.4.1 tree
(`67290a3`), 2026-11-30.

**Headline: +3.5% prefill throughput on the deployed checkpoint at the shipped `--ubatch 512`
(3 passes, every prompt length from 512 to 8192 tokens), +0.7..+1.5% on an IQ/GSQ checkpoint,
token generation unchanged, output bit-identical, 0 spills.** Details in section 6, verdict in
section 10.

Two questions the study answers:

1. Is any of the engine's matrix work running on the wrong instruction class (MFMA vs WMMA)?
2. Is LDS traffic per matrix op the limiter for the big prefill GEMMs - and if so, which knob moves
   it?

Two checkpoints, because one quant hides half the story:

* `<deploy>/models/Inkling-2-Mini-NVFP4-23.gguf` - the deployed model; MoE GEMMs run on the NVFP4
  WMMA path, which is what the change touches.
* `<deploy>/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` - an IQ/GSQ-RCO MoE checkpoint whose 24 MoE
  layers route to `src/kernels_moe_iq.hip`, which the change does **not** touch. It bounds how far
  the lever reaches.

Environment: Sapphire Nitro+ RX 7900 XT, `gfx1100`, 84 CUs / 42 MPs as HIP reports them,
19.98 GiB. ROCm core 10.2, HIP 7.17.26434, AMD clang 24.0.0git. Benchmarks ran with the test card
to itself: the host's other device and any resident serving process were pinned out with
`HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0` and never touched. Two guards are baked into the
harness because of how this box is set up (`raw/` here is the only part kept): `/tmp` is tmpfs, so
a scratch directory there competes with page cache for system RAM, and every measured run asserts
`MemAvailable >= 12 GiB` (`MIN_AVAIL_GIB`) before each invocation and writes scratch to disk. A
memory-tight host produces plausible-looking regressions and a trace that silently drops kernel
records, so a run that violates either guard is discarded rather than recorded.

Paths in this file are relative to this directory (`scripts/`, `raw/`), with one exception:
`scripts/spill_audit.sh` is the repository's, run from the repo root.

## 1. There is no MFMA path on this hardware

* `v_mfma_*` is CDNA-only. `clang --offload-arch=gfx1100` and `--offload-arch=gfx1201` both reject
  every MFMA form (syntax/verifier error), and `grep -ri mfma src include` is empty.
* Checked from the shipped binary, not the source (`scripts/wmma_isa_count.sh`,
  `raw/wmma_isa_counts.txt`): the fatbin in `build/nib` holds 21 device translation units for
  `gfx1100` carrying **2,519 `v_wmma_f32_16x16x16_f16_w32` sites and zero `v_mfma_*`** - and the
  count is the same before and after this change, which is its whole ISA footprint: no matrix
  instruction is added or removed.
* Flavour probing (`scripts/mb_matrix_lds.hip` T-A, register-only): `f16->f32acc` 102.7 (4 chains)
  / 111.1 TFLOP/s (8 chains), `f16->f16acc` 116.8 / 117.9, `u8->i32acc` 117.7 / 118.9. **RDNA3
  issues every WMMA flavour at the same rate** - neither FP16 accumulators nor an
  INT8/`i32_16x16x16_iu8_w32` quantisation path buys throughput here. Chain depth is what matters:
  1 chain 90.5 -> 2 chains 97.4 -> 4 chains 102.7 -> 8 chains 111.1 TFLOP/s; warp count
  4/8/16 at fixed per-thread work is irrelevant (115.9 / 115.1 / 113.8).
* `gfx1201` is also WMMA-only, but its ISA adds `v_wmma_{f32_16x16x32_bf16,f16,fp8_fp8,bf8_bf8,
  f8f6f4}` at `16x16x32/64/128` plus `v_wmma_scale16_f32_16x16x128_f8f6f4` /
  `v_wmma_scale_f32_16x16x128_f8f6f4` (MX block scale, up to 8x the MACs per instruction). That is
  where the NVFP4 path has real instruction-count headroom, on a `gfx1201` target rather than here.
* Static LDS ceiling per workgroup is **64 KiB on both** `gfx1100` and `gfx1201`
  (`ld.lld: local memory (65537) exceeds limit (65536)`), so `sparse_score_pages` at 61,696 B
  (`kernels_sparse_global.o`, `raw/spill_audit_patch.txt`) is already within ~4% of the limit.

## 2. The roof: fragment traffic per matrix op, not LDS bandwidth

`scripts/mb_matrix_lds.hip` (T-A/B/C/D) on the test card, 2026-11-30, `raw/microbench.txt`; `mb`
normalises by HIP's MP count (42) and assumes 2.70 GHz.

| test | result |
|---|---|
| T-A matrix only, >=4 chains | **103-119 TFLOP/s** = 8.0-9.1 clk per WMMA per MP |
| T-B LDS only, `ds_read_b128` fragment stream | 91.7 / 158.2 / 170.3 / **172.7** GB/s per MP at 1/2/3/4 blocks/MP (latency-limited) |
| T-C `TileGemm::compute()` shape, 2 blocks/MP, **with** `sched_barrier(0)` | (1,1) 64.3 · (1,4) 91.6 · (2,2) 96.3 · (2,4) 101.5 · (2,8) 101.8 · (4,4) 108.2 TFLOP/s |
| T-C same, **no** barrier | (1,4) 96.2 · (2,4) **108.6** · (2,8) 107.9 -> `sched_barrier(0)` in the k-loop costs **5.0 / 6.9 / 6.0%** on those three shapes |
| T-C implied LDS read rate | (1,4) 340.6-357.7 · (2,2) 286.6 · (2,4) 226.6-242.4 · (4,4) 161.1 GB/s per MP |
| T-C8 int8 fragments | reported 916 TFLOP/s - **not trustworthy**: above the machine's issue roof, the probe's fragment loads get folded away. T-A's u8 row is the number to use |

Two facts that decide the design:

1. Interleaved with WMMA issue the LDS stream reaches **226-382 GB/s per MP**, i.e. 1.3-2.2x the
   standalone T-B figure at the same occupancy - LDS ops hide in WMMA issue slots. A static
   128 B/clk/CU model predicts a bandwidth wall that does not exist.
2. Therefore the big GEMMs are **not** LDS-bandwidth bound. What predicts throughput is
   **fragment traffic per matrix op** (bytes of LDS read per WMMA, per warp, A+B) plus >=4 live
   accumulator chains:

| LDS bytes per WMMA | measured TFLOP/s (barrier / no barrier) | shape |
|---|---|---|
| 512 | 108.2 | (4,4) |
| 640 | 101.8 / 107.9 | (2,8) |
| 768 | 101.5 / **108.6** | (2,4) |
| 1,024 | 96.3 | (2,2) |
| 1,280 | 91.6 / 96.2 | (1,4) |
| 2,048 | 64.3 | (1,1) |

The density of the shipped kernels (`scripts/dsr_audit.py`: LDS reads + global loads per WMMA site,
per instantiation, all `gfx1100`; `raw/dsr_audit_base.txt` / `raw/dsr_audit_patch.txt`): the two
NVFP4 MoE tiers that dominate prefill - `moe_gate_up_wmma_kernel<64,4,2,64,FmtNVFP4>` and
`moe_down_wmma_kernel<64,4,2,128,FmtNVFP4>` - sit at **2.94** and **3.08** fragment LDS reads per
WMMA, the `128x128` dense/QKV3 tier at **2.25**, the `64x128` dense tier at **3.50**, 16-row dense
tiles 3.50-4.00. The change moves those two MoE rows to **2.44** and **2.75**, and the Q8 format of
the same tiers 3.12 -> 2.62 and 3.31 -> 3.06, so the effect comes from the warp grid and not from
the quant format. That is the lever, and it is a tiling lever, not an instruction-selection one.

## 3. Where prefill time goes (`rocprofv3 --kernel-trace`)

`nib bench -p 8192 -n 8 -r 1`, `--kv-type q4_1 --sparse-pages 224`, non-MTP, base build. `us/tok` =
kernel time / 8192 prefill tokens. Full tables: `raw/kernel_trace_nvfp4.txt`,
`raw/kernel_trace_iq3s.txt`.

NVFP4-23 (the deployed model):

| kernel | ub512 ms | % | us/tok | ub1024 ms | % | us/tok |
|---|---|---|---|---|---|---|
| `moe_gate_up_wmma_kernel` | 705.3 | 30.8 | 86.10 | 636.4 | 30.0 | 77.69 |
| `moe_down_wmma_kernel` | 353.9 | 15.5 | 43.20 | 312.8 | 14.7 | 38.18 |
| `inkling_fa_prefill_gqa_wmma_kernel` | 256.3 | 11.2 | 31.28 | 314.9 | 14.8 | 38.44 |
| `dense_q8_wmma_kernel` | 213.8 | 9.3 | 26.10 | 183.3 | 8.6 | 22.38 |
| `dense_q8_wmma_qkv3_kernel` | 148.0 | 6.5 | 18.06 | 129.5 | 6.1 | 15.81 |
| `inkling_ctrl_down_prefill_wmma_kernel` | 69.6 | 3.0 | 8.50 | 55.0 | 2.6 | 6.71 |
| `router_gemm_topk_prefill_wmma_kernel` | 49.4 | 2.2 | 6.03 | 28.2 | 1.3 | 3.45 |
| `detail::repack_nvfp4_to_soa_kernel` (one-time) | 47.9 | 2.1 | 5.85 | 47.5 | 2.2 | 5.80 |
| `moe_nvfp4_ship_fused192_kernel` | 46.6 | 2.0 | 5.69 | 46.7 | 2.2 | 5.70 |
| `r_prep_reltable_prefill_kernel` | 44.5 | 1.9 | 5.43 | 38.4 | 1.8 | 4.69 |
| `moe_combine_sconv_kernel` | 38.3 | 1.7 | 4.67 | 54.2 | 2.6 | 6.62 |
| `__amd_rocclr_fillBufferUnAligned` | 25.8 | 1.1 | 3.15 | 30.5 | 1.4 | 3.72 |
| **total GPU kernel time** | **2289.1** | 100 | | **2120.8** | 100 | |
| dispatches | 22,889 | | | 14,993 | | |
| WMMA-class share | 79.7% | | | 79.5% | | |

GSQ-RCO IQ3_S (24 IQ MoE layers, no NVFP4 MoE dispatch at all):

| kernel | ub512 ms | % | us/tok | ub1024 ms | % | us/tok |
|---|---|---|---|---|---|---|
| `iq_moe_gate_up_wmma_kernel` | 800.6 | 31.9 | 97.72 | 653.5 | 29.2 | 79.77 |
| `iq_moe_down_wmma_kernel` | 378.8 | 15.1 | 46.24 | 309.2 | 13.8 | 37.74 |
| `inkling_fa_prefill_gqa_wmma_kernel` | 260.3 | 10.4 | 31.77 | 320.3 | 14.3 | 39.10 |
| `dense_q8_wmma_kernel` | 217.3 | 8.7 | 26.53 | 187.5 | 8.4 | 22.89 |
| `dense_q8_wmma_qkv3_kernel` | 150.7 | 6.0 | 18.40 | 132.6 | 5.9 | 16.18 |
| `compute_iq_expert_amax_kernel` (one-time) | 60.5 | 2.4 | 7.39 | 60.7 | 2.7 | 7.40 |
| `moe_iq_down_wsum_kernel` | 51.5 | 2.0 | 6.28 | 51.5 | 2.3 | 6.28 |
| `moe_iq_gate_up_situ_kernel` | 40.8 | 1.6 | 4.98 | 40.9 | 1.8 | 4.99 |
| `repack_iq_blocks_kernel` (one-time) | 34.8 | 1.4 | 4.25 | 34.9 | 1.6 | 4.25 |
| **total GPU kernel time** | **2512.0** | 100 | | **2236.5** | 100 | |
| dispatches | 23,655 | | | 15,759 | | |
| WMMA-class share | 77.9% | | | 76.6% | | |

Readings:

* The MoE pair (gate_up + down) is **46.3%** of NVFP4 prefill at ubatch 512 and **44.7%** at 1024;
  on the IQ checkpoint the IQ pair is **47.0%** / **43.0%**. Different kernels, same role. Between
  them and the dense/QKV3 pair (15.8% NVFP4 / 14.7% IQ), the prefill GEMMs the change targets are
  62% of NVFP4 prefill GPU time.
* MoE cost per token is nearly flat in `--ubatch` (86.10 -> 77.69 us/tok NVFP4, 97.72 -> 79.77 IQ)
  even though expert-tile padding doubles at M=512 - MoE is at the fragment-issue roof for its
  shape, not row-count limited.
* FA prefill is the only stage that gets *worse* with a bigger micro-batch: 31.28 -> 38.44 us/tok
  (+23%) NVFP4, 31.77 -> 39.10 (+23%) IQ, because the intra-chunk causal block is quadratic in M.
  It is still worth running ubatch 1024: net pp8192 throughput at ubatch 1024 is **+9.5%** over
  ubatch 512 (3837.8 -> 4202.1 tok/s).
* Launch metadata from the same traces, via `scripts/tier_audit.py` (`raw/trace_tiers.txt`) - this
  is where occupancy lives:

  | tier (NVFP4, pp8192 / ubatch 512, base) | instancing | LDS | VGPR | blocks/CU ceiling |
  |---|---|---|---|---|
  | MoE gate_up, 816 disp (768 in the M=512 chunks + 48 tail) | `<TM=64, WM=4, WN=2, GOUT=64>` | 24,576 | 128 | 2 |
  | MoE down, 816 disp | `<64, 4, 2, 128>` | 24,576 | 128 | 2 |
  | MoE tail chunk, 48 + 48 disp | `<32, 2, 4, *>` | 20,480 | 104 | 3 |
  | dense Q8, N=2304 group, 768 disp | `<64, 128, 4, 2>` | 24,576 | 128 | 2 |
  | dense Q8, N=8704 group, 320 disp + QKV3 448 disp | `<64, 128, 4, 2>` | 24,576 | 128 | 2 |
  | IQ MoE gate_up 816 disp + IQ MoE down 816 disp | `<Q, 64, 4, 2>` | 24,576 | 128-144 | 2 |

  RDNA3 has 2 SIMD32 units per CU with 1,536 VGPRs per SIMD32 (24-VGPR wave32 allocation
  granularity, max 16 waves/SIMD) and 64 KiB LDS per CU, so for a 256-thread (8-wave) workgroup
  the ceiling is `min(2*min(16, floor(1536/alloc_vgpr))/8, floor(65536/LDS))` - the formula
  `tier_audit.py` prints (note: `raw/trace_tiers.txt` was captured before fixing `tier_audit.py`
  from 512 to 1,536 VGPRs/SIMD).

## 4. The change: rationale, mechanism, expected benefit

`src/kernels_wmma_prefill.hip`, three changes; none of them touches per-output-element math or
accumulation order (items 1-2 are pure tiling, item 3 is pure scheduling), so the change is
bit-exact by construction and the whole question is throughput.

**Rationale.** Section 2 says throughput on this die tracks fragment LDS traffic per matrix
instruction, and section 3 says the two MoE GEMM families plus the dense/QKV3 projections are 62%
of prefill GPU time. The hot instantiations of those families were running warp grids that give
each warp a long, thin strip of the output tile - `(FM,FN) = (1,4)` - which re-reads fragments far
more often per WMMA than a square strip does. Rebalancing the warp grid is a one-line launch-config
change with no math change.

1. `launch_moe_dispatch` (`M > 256` tier): `MoeCfg<64, 4, 2, 64, 4, 2, 128>` ->
   `MoeCfg<64, 2, 4, 64, 2, 4, 128>` - warp grid 4x2 -> 2x4, so the per-warp fragment grid goes
   **(1,4) -> (2,2)** for both gate_up and down. Fragment LDS reads per WMMA drop
   **2.94 -> 2.44** (gate_up: 128 reads instead of 160 over the same 64 WMMA sites) and
   **3.08 -> 2.75** (down: 96 instead of 120). TM/GOUT and the 24,576 B LDS footprint are unchanged;
   static VGPR goes 106 -> 115 (gate_up) and 102 -> 110 (down), and the runtime dispatch records
   (`raw/trace_tiers.txt`) report 128 VGPR / 2 blocks per CU before and after, so occupancy is
   untouched.
2. `launch_soa_q8_gemm_wmma`: new tier `M > 256 && n_blocks(M,N,128,128) >= target` ->
   `launch_dense_cfg<128, 128, 4, 2>`, the 8-warp `128x128` tile (2.25 fragment loads per WMMA)
   that was already dispatched for `M > 512 && n_blocks >= 2*target`. This extends it one `M` band
   lower (`256 < M <= 512`) and to GEMMs whose block count sits between `target` and `2*target`.
   Same tier added in `launch_soa_q8_gemm_wmma_qkv3` (`:1310`): previously the fused QKV3 GEMM
   only took the 8-warp `(4x2)` `128x128` tile at `M > 512 && n_blocks >= 2*target` (falling back
   to `64x128` at 3.50 loads per WMMA for `256 < M <= 512`), so adding the `M > 256 && n_blocks >=
   target` tier aligns QKV3 with `launch_soa_q8_gemm_wmma`.
3. Fragment-loop scheduling: 4 of the 5 `__builtin_amdgcn_sched_barrier(0)` sites in the file go
   away - two in `TileGemm::compute()` and two in `TileGemmMoe::compute()`, one at the top of each
   fragment k-loop and one at each B-fragment load (`:391,:399,:506,:514`). The site that stays is
   `:549`, `TileGemmMoe`'s super-step supply loop, where the barrier separates the LDS publish
   (`storeA` / `sstore_xor_2l`) from the consumers of the previous tile; that one is a real
   dependency guard, not scheduling slack. The microbench prices the removed barrier at
   **5.0 / 6.9 / 6.0%** on three fragment shapes (section 2).

**Expected benefit from the static numbers**: the MoE tiers move 30.8% + 15.5% of prefill GPU time
onto a point on the density curve that measures +5.2% faster `(1,4) -> (2,2)` (1,280 -> 1,024 B/WMMA)
while dense/QKV3 moves `(1,4) -> (2,4)` (1,280 -> 768 B/WMMA, +10.9% with barrier); QKV3 moves 6.5% of
runtime from 3.50 to 2.25 loads per WMMA; the barrier removal applies to every tier built on those
two `compute()` bodies. Call it single-digit percent on prefill, nothing on decode.

**Confirmed in the engine, not just on paper** (`raw/trace_tiers.txt`, identical dispatch counts on
both sides): at pp8192/ub512 the 816 gate_up + 816 down dispatches change instancing from
`<64,4,2,*>` to `<64,2,4,*>`, and 320 dense dispatches (the N=8704 group) + 448 QKV3 dispatches move
from `<64,128,4,2>` to `<128,128,4,2>`, while the 768-dispatch N=2304 dense group stays on
`<64,128,4,2>` - `n_blocks(512, 2304, 128, 128)` = 72 < `target` = 96, so neither gate takes it. At
ubatch 1024 it is the other way round: QKV3 is already on the wide tile on both sides, and the
384-dispatch N=2304 dense group is the one that switches.

**Two register-pressure costs, both recorded because they are invisible in the source.** The new
`128x128` dense tier allocates **192 VGPR at 32,768 B LDS**. With RDNA3's 1,536 VGPRs/SIMD (2
SIMD32s/CU), 192 VGPR still fits **2 blocks/CU** (8 waves/SIMD = 16 waves/CU, matching the 32 KiB
LDS ceiling of 2 blocks/CU — `raw/trace_tiers.txt` understated this as 1 block/CU using the old
512-VGPR/SIMD formula), but it sits directly on the 192-VGPR boundary with zero register headroom
before dropping to 1 block/CU at the next 24-VGPR step (216 VGPR). And the `TM=32` MoE
instantiation, which the change never edits, goes **104 -> 160-168 VGPR / 3 -> 2 blocks/CU** on
clang 24 as a side effect of the barrier removal; those are 96 of 1,632 MoE dispatches (the tail
chunk) and the smallest chunk in the run.

One evidential caveat on item 3: `sched_barrier` is a MachineScheduler hint, not an instruction. The
disassembly of both trees contains zero `sched_barrier` lines (the `sbar` column of `dsr_audit.py`
is 0 for every kernel on both sides), so the removal cannot be read off the ISA - it shows up as the
register/schedule shifts above and as the measured deltas in section 6.

## 5. How it was measured

Four binaries built from one tree by swapping the single HIP file the change touches
(`scripts/engine_staged.sh`, `BASE_BRANCH=main`), so everything outside that file is identical by
construction:

| stage | contents |
|---|---|
| b0 | base tree (`67290a3`) |
| b1 | fragment-grid rebalance of MoE + dense (`MoeCfg<64,2,4,…>`, dense `128x128` tier) |
| b2 | b1 + `sched_barrier(0)` dropped from the two prefill fragment loops |
| b3 | b2 + fused QKV3 gets the 8-warp `128x128` tier (= the shipped tree) |

Three interleaved passes over {pp512, pp1024, pp4096, pp8192} x {ubatch 512, 1024},
`nib bench -n 8 -r 2 -d 0` with `-c 262848 --kv-type q4_1 --sparse-pages 224`, with the card to
itself under the RAM guard, so each cell is 3 pass-means of 2 in-cell repeats. Raw logs:
`raw/engine_staged_nvfp4.txt`, `raw/engine_staged_iq3s.txt`; the tables below are regenerated by
`python3 scripts/agg_bench_ab.py <log>` into `raw/engine_staged_*_agg.txt`. The IQ3_S ladder reused
the **same** stage binaries (`SKIP_BUILD=1`), so the checkpoint is the only variable. The b0 and b3
binaries have the same sha256 in both quant runs, and the b3 binary is byte-identical to the
`build/nib` that the gate runs in section 6.5 were built from.

`UBATCHES` and `RUN_STAGES` narrow the ladder, but the CLI rejects `--ubatch` outside {512, 1024}
(section 7), so the `M <= 256` band is only reachable as a prefill tail chunk. Read every stage per
ubatch **and** per quant: a tier keyed on `256 < M <= 512` is inert at ubatch 1024 with a deep
prompt, and on an IQ checkpoint the NVFP4 MoE tiers never run at all. Scratch goes on disk
(`TMPDIR` defaults to `$SCRATCH/tmp`) and each invocation waits for `MemAvailable >= 12 GiB`
(`MIN_AVAIL_GIB`).

Reproduce everything:

```sh
hipcc -O3 --offload-arch=gfx1100 -o mb scripts/mb_matrix_lds.hip
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./mb 2.70        # T-A/B/C/D, ~90 s, no large allocs
scripts/wmma_isa_count.sh build/nib                          # matrix opcode class of the fatbin
rocprofv3 --kernel-trace -f csv -d . -o pp8 -- env-set nib bench -m <model> -c 262848 \
    --kv-type q4_1 --sparse-pages 224 --ubatch 512 -p 8192 -n 8 -r 1 -d 0
python3 scripts/agg_prof.py pp8_kernel_trace.csv 8192        # section 3 kernel tables
python3 scripts/tier_audit.py pp8/                           # what actually launched
SCRATCH=<work> BASE_BRANCH=main PASSES=3 MODEL=<deploy>/models/Inkling-2-Mini-NVFP4-23.gguf \
    scripts/engine_staged.sh                                 # section 6 ladder
SCRATCH=<work> BASE_BRANCH=main PASSES=3 SKIP_BUILD=1 MODEL=<deploy>/models/…IQ3_S.gguf \
    scripts/engine_staged.sh                                 # same binaries, other quant
python3 scripts/agg_bench_ab.py <work>/engine_staged.txt     # section 6 tables
scripts/trace_ab.sh                                          # rocprofv3 A/B trace, one ubatch
python3 scripts/agg_trace_ab.py base.csv patched.csv 8192    # section 6.3 kernel deltas
python3 scripts/dsr_audit.py build/kernels_wmma.o build/kernels_moe_iq.o   # loads per WMMA, per tier
scripts/sku_audit.sh src/kernels_wmma_prefill.hip            # per-target code objects, section 8
SCRATCH=<work> MODEL=<model> scripts/final_checks.sh         # build + gates on the shipped tree
SCRUB_LOCAL=<host-rules file> scripts/scrub.sh <files…>      # scrub + personal-info gate
```

The scrubber carries only host-independent rules (absolute home/mount paths, scratch-dir naming,
device serials / UUIDs / MACs). The machine-specific ones - host name, service names, the
deployment root, the session scratch leaf - live in an untracked file pointed at by `SCRUB_LOCAL`,
so the tool and this study never contain them while the gate still proves `raw/` is clean of them.

`scripts/mb_lds2.hip` is the standalone LDS read/write probe (read path 1.15-1.4 TB/s per MP at
3-4 blocks/MP; its write path is not trustworthy - the compiler removes stores with no consumers).
Every file under `raw/` passes `scripts/scrub.sh --check`.

## 6. Results

### 6.1 Engine A/B, NVFP4-23 (deployed), pp tok/s (mean of 3 passes)

| ubatch | prompt | b0 | b1 | b2 | b3 | b0->b1 | b1->b2 | b2->b3 | cumulative |
|---|---|---|---|---|---|---|---|---|---|
| 512 | pp512 | 4285.9 | 4322.6 | 4418.2 | 4438.2 | +0.86% | +2.21% | +0.45% | **+3.55%** |
| 512 | pp1024 | 4115.3 | 4168.2 | 4243.7 | 4271.5 | +1.29% | +1.81% | +0.65% | **+3.80%** |
| 512 | pp4096 | 3872.2 | 3917.3 | 3986.9 | 4005.4 | +1.16% | +1.78% | +0.47% | **+3.44%** |
| 512 | pp8192 | 3837.8 | 3887.0 | 3945.7 | 3971.0 | +1.28% | +1.51% | +0.64% | **+3.47%** |
| 1024 | pp512 | 4220.1 | 4275.9 | 4366.5 | 4396.2 | +1.32% | +2.12% | +0.68% | **+4.17%** |
| 1024 | pp1024 | 4521.6 | 4529.9 | 4575.7 | 4576.4 | +0.18% | +1.01% | +0.02% | +1.21% |
| 1024 | pp4096 | 4261.0 | 4261.2 | 4297.2 | 4296.0 | +0.01% | +0.85% | -0.03% | +0.82% |
| 1024 | pp8192 | 4202.1 | 4207.3 | 4244.6 | 4247.3 | +0.12% | +0.89% | +0.06% | +1.08% |

`tg8` (token generation, same cells) moves by -0.25..+0.05% at ub512 and -0.18..+0.14% at ub1024
across the whole change, against a pass-to-pass tg spread of 115.2-121.3 tok/s: unchanged.

### 6.2 Engine A/B, GSQ-RCO IQ3_S, same four binaries

| ubatch | prompt | b0 | b1 | b2 | b3 | b0->b1 | b1->b2 | b2->b3 | cumulative |
|---|---|---|---|---|---|---|---|---|---|
| 512 | pp512 | 3973.7 | 3995.4 | 4004.9 | 4032.2 | +0.55% | +0.24% | +0.68% | **+1.47%** |
| 512 | pp1024 | 3853.1 | 3868.9 | 3864.3 | 3890.1 | +0.41% | -0.12% | +0.67% | **+0.96%** |
| 512 | pp4096 | 3649.4 | 3657.1 | 3653.2 | 3674.5 | +0.21% | -0.11% | +0.58% | +0.69% |
| 512 | pp8192 | 3619.4 | 3627.9 | 3631.6 | 3656.4 | +0.23% | +0.10% | +0.68% | **+1.02%** |
| 1024 | pp512 | 3972.3 | 3988.7 | 3991.2 | 4023.1 | +0.41% | +0.06% | +0.80% | **+1.28%** |
| 1024 | pp1024 | 4493.4 | 4504.7 | 4503.7 | 4503.5 | +0.25% | -0.02% | -0.00% | +0.23% |
| 1024 | pp4096 | 4245.9 | 4244.1 | 4240.9 | 4237.5 | -0.04% | -0.08% | -0.08% | -0.20% |
| 1024 | pp8192 | 4171.2 | 4170.9 | 4170.9 | 4171.1 | -0.01% | -0.00% | +0.01% | -0.00% |

`tg8` spans 85.4-88.5 tok/s across passes, so the -0.15..+0.26% tg deltas between stages are
again nothing.

### 6.3 What the numbers say

* **+3.5% prefill on the deployed quant at the shipped `--ubatch 512`, at every prompt length from
  512 to 8192 tokens** (mean +3.57% over the four ub512 rows), with token generation unchanged.
* **Step attribution at ub512**: fragment-grid rebalance +0.86..+1.32%, barrier removal
  +1.51..+2.21% (the largest step, matching the 5-7% the microbench prices on the fragment shape),
  QKV3 tier +0.45..+0.65%.
* **The gain is a band effect, not a global one.** At ubatch 1024 with a deep prompt every chunk is
  M=1024: MoE runs the 8-warp `128x4x2` tier on both sides, so the grid rebalance is inert by
  construction, and the dense half of the change costs rather than wins there - the 384-dispatch
  N=2304 group switches to the `128x128` wide tile (192 VGPR / 32 KiB LDS, 2 blocks/CU) and `dense_q8_wmma_kernel` measures **+1.4%**.
  So b0 -> b1 is +0.01..+0.18% on the deep-prompt ub1024 rows and the ladder collapses to the
  barrier removal (+0.85..+1.01%), giving +0.82..+1.21% cumulative. The one ub1024 row that beats
  ub512 (pp512, +4.17%) is a 512-token prompt: one chunk of M=512, so both rebalanced tiers are
  live. Quote **+3.5% at `--ubatch 512`**, with that caveat. The knob for the ub1024 deep-prompt
  dense row is to gate the new tier at `M <= 512`; that variant was measured afterwards
  ([`moe_iq_lds_2026-11-30/NOTES.md` §7](../moe_iq_lds_2026-11-30/NOTES.md), 3 passes, the b0 -> b1
  step of `raw/engine_staged_variants_agg.txt`): it costs **-0.28% at pp4096 and -0.23% at pp8192**,
  and -0.32%/-0.31% in an earlier independent ladder staging the same variant (same sign,
  noise-level magnitude), i.e. the wide tile is the faster choice at M=1024 even though its kernel
  time is 1.4% higher. The cap is not applied, and the +1.4% row is not headroom - kernel time moved,
  throughput did not fall.
* **On the IQ checkpoint: +0.7..+1.5% at ubatch 512 and ~0 at ubatch 1024** (pp8192: -0.00%,
  exactly zero), which is what the code implies: the only kernels the change touches there are
  dense Q8 and QKV3, 14.7% of IQ prefill GPU time, while the IQ MoE pair - 47.0% of the runtime -
  is untouched.
* **Kernel-level A/B** (`rocprofv3` at pp8192, b0 vs b3, `raw/kernel_trace_*.txt`): NVFP4 ub512 -
  `moe_gate_up` **-6.2%**, `moe_down` **-5.1%**, `dense_q8_wmma_qkv3_kernel` **-3.6%**,
  `dense_q8` -0.4%, total GPU kernel time **-2.7%**. IQ3_S ub512: total **-0.7%**
  (`iq_moe_*` -0.4%, i.e. noise; QKV3 **-4.5%**, `dense_q8` -1.7%). At ub1024 the NVFP4 total moves
  -0.4% and the IQ total 0.0%. The engine-level +3.5% is larger than the -2.7% kernel-time delta
  because pp throughput also absorbs the gap the faster kernels leave between dispatches.
* **No behavioural change.** `nib selftest` on three checkpoints (NVFP4, NVFP4+MTP, IQ3_S) is
  byte-identical between b0 and b3 apart from timing lines - `max_diff` 0.51299 /
  `cos_sim` 0.9995887 for NVFP4, 0.81369 / 0.9995041 for IQ3_S, sampler chi2 identical
  (`raw/selftest_*_b{0,3}.txt`).

### 6.4 Decode is unchanged, on purpose

The prefill-side barrier win does not carry to decode: deleting all 20 `sched_barrier(0)` calls from
the decode-side files (`kernels_decode_fused.hip` 5, `kernels_step7h_fused.hip` 6,
`kernels_step7i_fused.hip` 2, `kernels_step7j_fdot2.hip` 4, `kernels_gemv_soa.hip` 3) left tg
unchanged, 118.13 vs 117.98 tok/s. Decode is DRAM/GEMV bound; the WMMA issue pressure that made the
barrier harmful in prefill fragments is not present. Not committed, and the tg columns of the
ladder above are the confirmation that this change does not disturb it.

### 6.5 Correctness and allocation gates, re-run on the shipped tree

`raw/final_checks.txt`, `raw/spill_audit_{base,patch}.txt`, `raw/kernel_test_{base,patch}.txt`:

* Clean build, 0 compiler warnings.
* `scripts/spill_audit.sh`: AUDIT PASS - 22 objects, 0 SGPR spills, 0 VGPR spills, 0 private
  segment, 0 stubs, both trees. `kernels_wmma.o`: 28 kernels, maxVGPR 190, maxLDS 34,336 B.
* `./build/nib_kernel_test`: "ALL 9 RDNA KERNEL SUITES PASSED", 15 `[PASS]` lines, 0 FAIL, both
  trees (suite 2 covers the QKV3 gate, suite 9 the co-residency deadlock guard).
* `nib selftest` on NVFP4, NVFP4+MTP and IQ3_S: PASS, verdict/checksum lines identical to the b0
  and b3 captures.

## 7. Tried and rejected

| variant | result |
|---|---|
| MoE `TM=32` up to M=1024 (`MoeCfg<32,2,4,…>`) | **-11.1%** at pp4096 (3548 vs 3982). Less padding, but the shape collapses to (1,2) and `max_tiles(512,32)=256` inflates the block grid. |
| MoE `GOUT=128` (gate_up BN=128, FN=2), 2.0 loads per WMMA | **-11.0%** (3550 vs 3990). |
| MoE `TM=96` (FM=3), 1.33 loads per WMMA | **-2.0%** (3915 vs 3976 at pp8192). |
| MoE `BN=128` with 8 warps, to reach (2,8) | **compile-time reject**: `static_assert(NT >= 2 * BN, "at least 2 threads per B row")` in `TileGemmMoe`. Same for MoE 4-warp (2,4). And with the barrier gone the microbench gives (2,4) 108.6 vs (2,8) 107.9 TFLOP/s, so the shape is not worth chasing anyway. |
| Removing the last `sched_barrier(0)` (super-step supply loop, `:549`) | -0.2% (pp8192) / +0.1% (pp4096), i.e. noise. It stays; no further barrier freedom is available in the file. |
| FP16-accumulator WMMA (`f16_16x16x16_f16_w32`, `_tied_w32`) | 116.8 vs 111.1 TFLOP/s roof - no headroom, and it costs precision. |
| INT8 `i32_16x16x16_iu8_w32` path | 117.7-118.9 vs 111.1 - ~5% at best, no rate advantage on RDNA3. T-C8's 916 TFLOP/s is a probe artefact, not a measurement. |
| Decode-side barrier removal | 0.0% tg, twice (section 6.4). |
| FA fast-outside skip; split-K gate raised to `2 * MAX_UBATCH` | both 0.0% at pp4096/pp8192, ubatch 512 and 1024. FA is off the critical path at these shapes (section 3). |
| MFMA | not encodable on `gfx1100` / `gfx1201` (section 1). |
| Small-microbatch A/B (`--ubatch` 128/256) | **not measurable**: the CLI accepts 512 or 1024 only, so the `M <= 256` band is just the tail chunk of a prefill (96 of 1,632 MoE dispatches at pp8192/ub512). |

`MoeCfg<64, 2, 4, 64, 2, 4, 128>` is a local optimum on this knob: pushing fragment density *down*
(BN=128) hurts as much as pushing it *up*. What the 64x64 gate_up tile buys is 64 WMMA tiles per
block (amortised B reload and per-tile bookkeeping) at 24 KiB LDS, i.e. 2 blocks = 16 wavefronts
per CU; both alternatives cut either tiles per block or blocks per expert. The padding argument is
weaker than it looks: with ~32 rows per expert a TM=64 tile is already one tile per expert, so
TM=32 removes no padding at all.

## 8. RDNA SKU portability (RX 7900 XTX, 7800 XT, 7600 XT, APUs)

Nothing here changes ISA usage: no new intrinsics, no tile shape that was not already instantiated
for another `M`, no launch config that actually runs above 32 KiB LDS. The change is
launch-configuration only, and the `n_blocks(M,N,...) >= 2 * device_cu_count()` gates adapt
themselves to the CU count of the part. The fatbin carries the same 2,519 WMMA sites with and
without it (section 1).

Register/LDS allocation on the file the change touches, per target (`scripts/sku_audit.sh`,
`raw/sku_audit_base.txt` / `raw/sku_audit_patch.txt`):

| target | kernels | vgpr spills | sgpr spills | max VGPR base -> patched | max LDS |
|---|---|---|---|---|---|
| gfx1100 (7900 XT / **XTX**) | 28 | 0 | 0 | 190 -> 190 | 34,336 |
| gfx1101 (7800 XT) | 28 | 0 | 0 | 190 -> 190 | 34,336 |
| gfx1102 (7600 / 7600 XT) | 28 | 0 | 0 | 190 -> 190 | 34,336 |
| gfx1103 (APU) | 28 | 0 | 0 | 190 -> 190 | 34,336 |
| gfx1200 (RDNA4, unmeasured) | 28 | 0 | 0 | **174 -> 188** | 34,336 |
| gfx1201 (not measured here) | 28 | 0 | 0 | **174 -> 188** | 34,336 |

* RDNA3 allocation is unchanged. RDNA4 is not: dropping the fragment-loop barriers lets the
  scheduler keep 14 more live registers there (174 -> 188), still 0 spills, still inside the
  255-VGPR ceiling. Nothing was measured on RDNA4 - this configuration runs only on the 7900 XT -
  so read it as "no allocation regression on the arch that was measured, a modest register
  increase on the arch that was not".
* `hipcc -x hip --offload-arch=<gfx1100|1101|1102|1103|1200|1201> -fsyntax-only
  src/kernels_wmma_prefill.hip` is clean on all six targets.
* The 32 KiB block size the new tiers use is inside the 64 KiB workgroup-LDS limit both gfx1100 and
  gfx1201 accept (probed by compiling a workgroup with 65,537 B of static LDS), keeping both 32 KiB
  tiers at 2 blocks/CU within the 64 KiB/CU LDS budget.
* Whole-build audit clean on both sides (HIP 7.17 / clang 24): 22 objects, 0 spills, 0 private
  segment, 0 stubs. The IQ MoE object is identical between the two: 59 kernels, maxVGPR 189,
  maxLDS 36,928 B (`raw/sku_audit_iq_{base,patch}.txt`).
* **ROCm 7.2.4 / AMD clang 22 compatibility note:** The original `raw/sku_audit_*` and `raw/spill_audit_*` logs above were captured on pre-release HIP 7.17 / AMD clang 24 (6 targets, excluding RDNA3.5). On shipping ROCm 7.2.4 / AMD clang 22, dropping the fragment-loop `sched_barrier(0)` calls together with the per-row `if (FM == 1 || live[i])` branch in `TileGemmMoe::compute()` caused `moe_gate_up_wmma_kernel<64,2,4,64,FmtNVFP4>` to hit 256 VGPR with 11-14 VGPR spills across all 8 targets (`gfx1100..gfx1201`). Guarding the four fragment-loop `sched_barrier(0)` removals behind `__clang_major__ >= 24` and omitting the redundant per-row `live[i]` branch for `BM <= 64` (`if (FM == 1 || BM <= 64 || live[i])`) restores 0 SGPR spills, 0 VGPR spills, 0 private segment, and 0 stubs in `kernels_wmma.o` across all 8 targets (`gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201`) on ROCm 7.2.4 (maxVGPR 191 on RDNA3/3.5, 177 on RDNA4; `moe_gate_up<64,2,4,64,FmtNVFP4>` 117 VGPR on `gfx1100`, 98 VGPR on `gfx1200`).

## 9. Headroom left on RDNA3

1. **The IQ MoE GEMM path, which this change does not touch.** On the IQ3_S checkpoint
   `iq_moe_gate_up` + `iq_moe_down` are **47.0%** of ub512 prefill GPU time over 1,632 dispatches,
   and `tier_audit.py` shows them running `<Q, TM=64, WM=4, WN=2, …>` - the exact (1,4) shape this
   change fixed on the NVFP4 side - at 24,576 B LDS, 128-144 VGPR, 1-2 blocks/CU.
   `kernels_moe_iq.hip` carries **4 `sched_barrier(0)` sites** (`:1199,1207` inside the fragment
   k-loop, `:1249,1271` guarding the `storeA`/`store_xor` publish before `__syncthreads`), and
   `dsr_audit` puts their fragment density at **3.06 / 3.34** LDS reads
   per WMMA - *worse* than the NVFP4 MoE tiers were (2.94 / 3.08) - across 33 WMMA instantiations
   spanning 1.88-3.34 (`raw/dsr_audit_base.txt`). Its tier table
   (`src/kernels_moe_iq.hip:1591-1599`) is `IqMoeCfg<128,4,2,64,4,2,128>`,
   `IqMoeCfg<64,4,2,64,4,2,128>` (the line the trace shows running at ubatch 512) and
   `IqMoeCfg<32,2,4,64,2,4,128>` - the same config shape as `MoeCfg`. Both levers look drop-in;
   neither is exercised here, and `kernels_moe_iq.hip` is byte-identical between the two trees
   measured above, which is why the IQ gain is +0.7..+1.5% instead of +3.5%. Applying the same two
   edits to `IqMoeCfg<64,4,2,…>` is the highest-value follow-up: section 2 prices that
   fragment-density band at 5-15%, section 6.3 measured the same levers at -6.2% on 30.8% of NVFP4
   prefill, and the IQ3_S ladder in section 6.2 is already the harness for it.
   **Follow-up result** ([`moe_iq_lds_2026-11-30/NOTES.md`](../moe_iq_lds_2026-11-30/NOTES.md)):
   the warp-grid half of the lever landed and is bigger than it was on the NVFP4 side - **IQ3_S
   prefill +3.0..+4.1% at ubatch 512, +0.8..+1.0% at ubatch 1024** (`TM = 64` and `TM = 128` tiers
   rebalanced to 2x4, IQ MoE kernel time -4.9% / -4.5%). The `TM = 128` half is the weaker of the two
   and its static signature did not move, so it was re-measured in a second ladder that stages that
   line alone (+0.82..+1.03%, §5.6 there) and is kept on measurement. The barrier half did not:
   removing the two fragment-loop fences measured **+0.16% mean over the 8 cells** of a 3-pass ladder
   (range -0.11..+0.61%) while pushing the `TM = 32` tail tiers from 75 to 149 VGPR, so the fences
   stay.
2. **Small-kernel tail = 20.3% of NVFP4 ub512 prefill, 22.1% on IQ.** NVFP4:
   `repack_nvfp4_to_soa` 2.1% (one-time, 46 dispatches - do not read it off a short pp1024 profile),
   `moe_nvfp4_ship_fused192` 2.0%, `r_prep_reltable` 1.9%, `moe_combine_sconv` 1.7%, `mix_2304` +
   `mix_dual_2304` 2.5%, `qkv_qkvr_prep_fused_decode` 1.2%, `__amd_rocclr_fillBufferUnAligned` 1.1%
   over 1,608 memsets, `fa_decode_combine` 1.0%. On IQ: `compute_iq_expert_amax` 2.4%,
   `moe_iq_down_wsum` 2.0%, `moe_iq_gate_up_situ` 1.6%, `repack_iq_blocks` 1.4%. Highest
   certainty-of-gain per unit of risk after (1).
3. **`128x128`-class dense/QKV3 tiles sit at the 2-blocks/CU register and LDS ceiling.** At
   190-192 VGPR (8 waves/SIMD = 16 waves/CU on RDNA3's 1,536 VGPRs/SIMD) and 32,768 B LDS, both
   resources cap the tier at 2 blocks/CU with zero VGPR headroom (the next 24-VGPR allocation step
   drops to 1 block/CU). Any further gain there has to come from fewer live fragments (split-K,
   staging accumulators through LDS in the epilogue), not a wider warp grid.
4. **Decouple the FA chunk size from `--ubatch`.** Still the only stage that regresses with bigger
   micro-batches (+23% us/tok on both quants), but far less urgent now that ubatch 1024 is +9.5%
   net at pp8192; the `M`-keyed tiers are what make ubatch 1024 cheap at short prompts (+4.17% at
   ub1024/pp512).
5. **The sparse-global stage is the tree's other big LDS consumer** and this change does not reach
   it: `kernels_sparse_global.o` compiles 32 kernels with maxLDS **61,696 B** (within ~4% of the
   workgroup limit) and maxVGPR 215, and its score+FA fragment loops keep 2 `sched_barrier(0)`
   sites. At `--sparse-pages 224` it stays under ~1.5% of pp8192 prefill GPU time on both
   checkpoints, so neither lever would pay there today.
6. **RDNA4 is a different conversation.** Same WMMA-only class, but `16x16x32/64/128` and
   `v_wmma_scale*_f8f6f4` give 2-8x MACs per instruction for the NVFP4/MX path, so the
   instruction-count problem that dominates here largely disappears there. Work on
   `kernels_wmma_fp8_rdna4.hip` should target those mnemonics instead of extending this tiling.

What is **not** headroom: the `128x128`-class tiers sit at the 192-VGPR / 32 KiB LDS 2-blocks/CU ceiling (no register headroom for wider tiles without dropping to 1 block/CU);
the barrier removal already spends registers on the `TM=32` gate_up instantiation (84 -> 164 VGPR
with its 96 LDS reads per 32 WMMAs unchanged), which matters only if an `M <= 256` path ever becomes
hot again (section 7: this CLI cannot select one today); decode-side barriers are closed (0.0%,
twice); and the `TM=32`/`GOUT=128`/`TM=96` MoE perturbations are all measured worse.

## 10. Conclusion

* **Instruction-class question: closed.** There is no MFMA on `gfx1100`/`gfx1201`; the shipped
  fatbin runs 2,519 `v_wmma_f32_16x16x16_f16_w32` sites and zero `v_mfma_*`, before and after the
  change. RDNA3 issues every WMMA flavour at one rate, so no flavour change (f16 accumulators,
  int8) buys throughput here.
* **LDS question: answered.** The big GEMMs are not LDS-bandwidth bound (226-382 GB/s per MP while
  interleaved, 1.3-2.2x the standalone probe). The predictor is fragment traffic per matrix op plus
  >=4 live accumulator chains, and the change moves the two hot NVFP4 MoE tiers from 2.94 / 3.08 to
  2.44 / 2.75 fragment loads per WMMA without touching occupancy.
* **Gains measured from the change**: **+3.5% prefill throughput on the deployed quant at the
  shipped `--ubatch 512`** (+3.55 / +3.80 / +3.44 / +3.47% at pp512 / pp1024 / pp4096 / pp8192,
  3 passes each; +4.17% at ubatch 1024 / pp512, and +0.8..+1.2% at ubatch 1024 with deep prompts,
  where half the change is inert by construction), **+0.7..+1.5% on the IQ checkpoint** at ubatch
  512 and 0.0% at ubatch 1024, token generation unchanged (-0.25..+0.14%, inside the
  115-121 / 85-88 tok/s pass spread). Kernel time at pp8192/ub512: MoE gate_up -6.2%, down -5.1%,
  QKV3 -3.6%, total -2.7%.
* **Risk profile**: output bit-identical on three checkpoints, 9/9 kernel suites, 0 spills / 0
  stubs on all six RDNA targets on clang 24 (and all eight `gfx1100..gfx1201` targets on ROCm 7.2.4 / clang 22 with the clang < 24 compatibility guard), `128x128` dense/QKV3 at the 192-VGPR 2-blocks/CU boundary and the `TM=32` MoE tail tier moving 3 -> 2 blocks/CU on clang 24 (section 4) -
  paid by kernels that are not the bottleneck at the shipped `--ubatch`.
* **Highest-value follow-up**: the same two levers on `IqMoeCfg<64,4,2,…>`, 47% of IQ-checkpoint
  prefill and untouched here (section 9.1).
