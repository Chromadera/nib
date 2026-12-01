# RX 7900 XT — IQ MoE grouped GEMM: warp grid rebalance on the IQ path

Measurement record for the launch-configuration change in `src/kernels_moe_iq.hip`: both IQ MoE
grouped-GEMM tiers in `launch_moe_iq_prefill_wmma` move from a 4x2 to a 2x4 warp grid. Measured on
the tree that already carries the NVFP4 fragment-tiling change
([`matrix_roofline_2026-11-28/NOTES.md`](../matrix_roofline_2026-11-28/NOTES.md)), 2026-11-30.

**Headline on an IQ/GSQ-RCO checkpoint: +3.0..+4.1% prefill at the shipped `--ubatch 512`,
+0.8..+1.0% at `--ubatch 1024` (3 interleaved passes, prompts 512..8192 tokens), decode unchanged,
output bit-identical, 0 spills.** IQ MoE kernel time: gate_up −4.9%, down −4.5% at `--ubatch 512`.
The NVFP4 checkpoint is untouched by construction and measures as a no-op (control ladder
−0.16..+0.15%). Details in section 5, verdict in section 10.

Two checkpoints, because only one of them has IQ experts:

* `<deploy>/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` — 24 MoE layers routed through
  `src/kernels_moe_iq.hip`; this is the model the change acts on.
* `<deploy>/models/Inkling-2-Mini-NVFP4-23.gguf` — the deployed NVFP4 checkpoint, which never
  dispatches an IQ MoE kernel; it is the control that proves the change stays inside the IQ path.

Environment: Sapphire Nitro+ RX 7900 XT, `gfx1100`, 84 CUs / 42 MPs as HIP reports them, 19.98 GiB.
ROCm core 10.2, HIP 7.17.26434, AMD clang 24.0.0git. The test card ran to itself: the host's other
device and any resident serving process were pinned out with `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES`,
and each measurement pass waits for a free-memory floor before starting (`MIN_AVAIL_GIB` in the
harness) so nothing on the host could page mid-run.

---

## 1. Why this path

The previous study's kernel table put the IQ MoE pair at 47% of IQ-checkpoint prefill and noted it
was identical between its base and its patch — the NVFP4 tiling change never touched it. The base
trace here re-measures the same thing (`raw/kernel_trace_iq3s_ub512.txt`):

| kernel | ms @ pp8192, `--ubatch 512` | share of prefill | dispatches |
|---|---|---|---|
| `iq_moe_gate_up_wmma_kernel` | 790.89 | 31.9% | 816 |
| `iq_moe_down_wmma_kernel` | 374.29 | 15.1% | 816 |
| **pair** | **1165.18** | **47.0%** | 1632 |
| everything else | 1312.45 | 53.0% | 22,023 |

That is 2.5x the biggest NVFP4 GEMM family, and it runs through its own template family
(`IqMoeCfg` / `TileGemmMoeIqF16`) which had never been through the fragment-traffic audit.

## 2. The change

Two dispatch lines in `launch_moe_iq_prefill_wmma` (`src/kernels_moe_iq.hip`), one per chunk-size
tier. Nothing else in the file changes; no kernel body, no LDS layout, no launch bound, no thread
count, no dispatch count.

| tier (chunk `mc`) | before | after |
|---|---|---|
| `mc > 512` — `--ubatch 1024` chunks | `IqMoeCfg<128, 4, 2, 64, 4, 2, 128>` | `IqMoeCfg<128, 2, 4, 64, 2, 4, 128>` |
| `256 < mc <= 512` — everything at `--ubatch 512` | `IqMoeCfg<64, 4, 2, 64, 4, 2, 128>` | `IqMoeCfg<64, 2, 4, 64, 2, 4, 128>` |
| `mc <= 256` — tail chunks | `IqMoeCfg<32, 2, 4, 64, 2, 4, 128>` | unchanged (already 2x4) |

`IqMoeCfg<TM, GWM, GWN, GOUT, DWM, DWN, DBN>`: `GWM/GWN` and `DWM/DWN` are the warp grids of the
gate_up and down grouped GEMMs. Both stages move together in each tier, so the workgroup stays at
`GWM*GWN*32 = 256` threads, which is also what `static_assert(NT == 2 * BN)` pins `BN` to.

Which tier runs is a function of `--ubatch`, and this is the whole explanation of the result shape:
at `--ubatch 512` every chunk is ≤ 512, so the `TM = 64` tier carries the prompt; at
`--ubatch 1024` with a prompt length that is a multiple of 1024 every chunk is `M = 1024`, so only
the `TM = 128` tier runs.

## 3. Mechanism: fragment loads per matrix instruction

`TileGemmMoeIqF16<Q, BM, BN, WARPS_M, WARPS_N, PAIRED>` splits its tile across the warp grid and
each warp then runs an `FM x FN` grid of `nib_wmma` sites, with `FM = (BM/WARPS_M)/16` and
`FN = ((BN'/WARPS_N)/16) * (2 if PAIRED else 1)` (`BN' = BN/2` for the paired gate_up stage, which
computes gate and up from one B tile). Per k step a warp loads `FM` A fragments and `FN` B
fragments and issues `FM*FN` matrix ops, so fragment loads per matrix op are
`1/FM + 1/FN` — the quantity `scripts/dsr_audit.py` reads back off the ISA as `ds_r / WMMA`, and
the quantity the microbench in the previous study showed throughput to track.

`TM = 64` (gate_up `BN = 2*S1_OUT = 128`, `BN' = 64`; down `BN = DBN = 128`), 8 warps:

| warp grid | (FM, FN) | sites | loads / k step | loads per site |
|---|---|---|---|---|
| 4x2 (before) | (1, 4) | 4 | 1 + 4 = 5 | 1.25 |
| 2x4 (after) | (2, 2) | 4 | 2 + 2 = 4 | **1.00** |

−20% fragment loads. `scripts/dsr_audit.py` reads the change back off the ISA: its `ds_r` column
(`ds_read_*`/`ds_load_*` over the whole kernel body) drops by exactly that factor - 160 → 128 for
the 64-site `Q9`/`Q11` gate_up instantiations, 40 → 32 for the 16-site formats and for both down
stages (section 6 table). Its `(ds+g)/W` column adds the global fragment loads, and there the two
stages part company: on gate_up `g_ld` is unchanged, so the combined figure falls with `ds_r`
(Q9 3.06 → 2.56, Q11 3.34 → 2.84), while on the down stage the compiler replaces the LDS reads it
saves with global fragment loads (Q3 16 → 24, Q4 48 → 56), leaving the combined figure flat at 3.50
and 5.50. The down kernel still measures −4.5% (section 5.5), which is the cleanest evidence in this
study that it is LDS-read pressure specifically, not fragment fetches in general, that costs on this
hardware - and it matches the microbench finding in the previous study that `ds_r` per matrix op is
the predictor. Accumulators per warp are `FM*FN = 4` either way, so this is not a
register-for-traffic trade: VGPR moves +1..+4, LDS footprint is byte-identical, and the runtime
launch configuration is unchanged (section 5.5). The square `FM = FN` grid is the minimum of
`1/FM + 1/FN` at a fixed warp count; `(4, 1)` is the mirror of the old shape and is as bad as it was.

`TM = 128` is different, and the difference is worth stating plainly: the tile is not square in the
fragment domain (`FM` from `BM = 128`, `FN` from `BN' = 64`), so flipping the grid only swaps
`(2,4) → (4,2)` — 6 loads per 8 sites either way, and `ds_r` is unchanged (192 → 192 for
`Q9`/`Q11` gate_up, 48 → 48 for the rest). Worse, on the down stage `g_ld` rises (Q3 28 → 44,
Q4 60 → 76), so its combined `(ds+g)/W` goes *up* (2.38 → 2.88, 3.38 → 3.88). This second line is
**shipped on measurement alone**: the effect it produces (section 5.1, +0.6..+1.0% in the band where
the tier runs, consistent in sign across all nine paired cells of that ladder, and reproduced at
+0.8..+1.0% by a second ladder that stages this line alone, section 5.6) is not a traffic reduction,
and the gain is carried by the gate_up stage (trace: gate_up −2.1%, down +0.6% at
`--ubatch 1024`, one trace per side). The plausible mechanism for the gate_up side is LDS row
spacing of the B fragments —
`WTN` goes from 32 rows per warp to 16, so the swizzled `lds_frag_xor()` reads move between banks
differently — but this study did not separate that from code-layout effects, so it is recorded as
measured, not derived. Section 7 records the variant that rebalances the gate_up stage only, which
measured slightly worse.

## 4. How it was measured

`docs/rx7900xt/matrix_roofline_2026-11-28/scripts/engine_staged.sh` builds one binary per change
step and runs them interleaved, same host, same model, same flags, 3 full passes; this branch
generalized it to swap more than one HIP file per stage (`FILES=`), which is all that changed in the
harness.

* stages: `b0` base tree, `b1` + `TM = 64` grid, `b2` + `TM = 128` grid
* engine bench: `nib bench -m <model> -c 262848 --kv-type q4_1 --sparse-pages 224 --ubatch U -p P -n 8 -r 2 -d 0`
* grid: `--ubatch {512,1024}` x `pp {512,1024,4096,8192}`, 3 interleaved passes = 72 runs
* replication ladder: `TM = 128` staged on its own (`b2` = `TM = 128` only), `--ubatch 1024` x
  `pp {512,1024,4096,8192}`, 3 passes = 36 runs (`raw/engine_staged_tm128only*.txt`, section 5.6)
* rejected-variant ladder: the dense-tier cap and the barrier removal carried as their own stages,
  4 stages x 8 cells x 3 passes = 96 runs (`raw/engine_staged_variants*.txt`, section 7)
* aggregation: `scripts/agg_bench_ab.py` (per-cell mean across passes, then step deltas)
* control: same binaries on the NVFP4 checkpoint, `SKIP_BUILD=1`, 3 passes, 48 runs
* mechanism: `scripts/trace_ab.sh` (`rocprofv3 --kernel-trace`) on base and final at both ubatches,
  aggregated with `scripts/agg_trace_ab.py` and `scripts/tier_audit.py`
* statics: `scripts/spill_audit.sh`, `scripts/sku_audit.sh`, `scripts/dsr_audit.py`,
  `scripts/wmma_isa_count.sh`
* correctness: `scripts/final_checks.sh` (build, spill audit, `nib_kernel_test`, `nib selftest` on
  both checkpoints, byte-level verdict/checksum diff)

Every number below comes from a file in `raw/`; the raw set is scrubbed of host paths and device
serials (`scripts/scrub.sh --check`).

## 5. Results

### 5.1 Prefill throughput (`raw/engine_staged_iq3s_agg.txt`, mean of 3 passes, tok/s)

| ubatch | prompt | base | +TM=64 | +TM=128 | TM=64 step | TM=128 step | cumulative |
|---|---|---|---|---|---|---|---|
| 512 | 512 | 4066.8 | 4215.0 | 4231.9 | +3.64% | +0.40% | **+4.06%** |
| 512 | 1024 | 3903.3 | 4060.5 | 4060.1 | +4.03% | −0.01% | **+4.02%** |
| 512 | 4096 | 3704.5 | 3829.9 | 3832.2 | +3.39% | +0.06% | **+3.45%** |
| 512 | 8192 | 3677.6 | 3791.7 | 3789.3 | +3.10% | −0.06% | **+3.04%** |
| 1024 | 512 | 4027.0 | 4166.1 | 4216.7 | +3.45% | +1.21% | **+4.71%** |
| 1024 | 1024 | 4519.9 | 4531.0 | 4563.9 | +0.25% | +0.72% | **+0.97%** |
| 1024 | 4096 | 4260.3 | 4259.0 | 4298.0 | −0.03% | +0.92% | **+0.88%** |
| 1024 | 8192 | 4194.3 | 4189.7 | 4228.3 | −0.11% | +0.92% | **+0.81%** |

The step columns do the tier bookkeeping exactly as section 2 predicts: the `TM = 64` step pays
where the `TM = 64` tier runs (every cell at `--ubatch 512`, and `--ubatch 1024` / pp 512 where the
whole prompt is one 512-token chunk) and is flat where it does not; the `TM = 128` step pays only
from pp 1024 up at `--ubatch 1024`, plus `+1.21%` at pp 512 there, where the tier cannot run. That
last cell is the ladder-offset artifact section 5.6 measures directly: with the `TM = 128` line
staged alone, the same cell reads -0.35%.

### 5.2 Pass-to-pass consistency (`raw/engine_staged_iq3s.txt`)

* `TM = 64` step in the tier's band: **15/15 paired cells positive**, +1.75% to +4.79%, tightest at
  pp 8192 (+3.10/+3.11/+3.09).
* `TM = 128` step in its band: **9/9 paired cells positive**, +0.60% to +0.97%, tightest at pp 8192
  (+0.90/+0.95/+0.92).
* In the bands where a tier cannot run, the steps read as noise: −0.28..+0.61% for `TM = 64` at
  `--ubatch 1024` / pp ≥ 1024, −0.15..+0.74% for `TM = 128` at `--ubatch 512`. The one out-of-band
  value that stands out, +1.21% for the `TM = 128` step at ubatch 1024 / pp 512, is reproduced
  nowhere else and measures -0.35% in the ladder that stages that line alone (section 5.6).
* Both steps replicate in a second independent ladder. The `TM = 64` step in
  `raw/engine_staged_variants_agg.txt` (its b1 -> b2 step): 15/15 in-band paired values positive,
  +2.95..+4.22%. The `TM = 128` step in `raw/engine_staged_tm128only_agg.txt` (its b0 -> b2 step):
  +1.03/+0.90/+0.82% at the three in-band cells (section 5.6).

### 5.3 Decode

Token generation over the same runs: −0.36% to +0.10%, i.e. inside run-to-run spread. Decode does
not use these kernels; the only path by which they could matter is code layout.

### 5.4 NVFP4 control (`raw/engine_staged_nvfp4_agg.txt`)

Same two binaries, NVFP4 checkpoint, 3 interleaved passes: every cell between −0.16% and +0.15%,
mean −0.02%. The change is confined to the IQ path as intended, and this is also the measurement
floor of the harness: ±0.2% per cell on 3-pass means.

### 5.5 Kernel time and launch configuration (rocprofv3, pp 8192)

| ubatch | kernel | base ms | final ms | delta | dispatches |
|---|---|---|---|---|---|
| 512 | `iq_moe_gate_up_wmma_kernel` | 790.89 | 752.20 | **−4.9%** | 816 → 816 |
| 512 | `iq_moe_down_wmma_kernel` | 374.29 | 357.39 | **−4.5%** | 816 → 816 |
| 512 | total GPU kernel time | 2477.63 | 2441.26 | −1.5% | 23,655 → 23,655 |
| 1024 | `iq_moe_gate_up_wmma_kernel` | 649.48 | 635.97 | −2.1% | 432 → 432 |
| 1024 | `iq_moe_down_wmma_kernel` | 306.78 | 308.56 | +0.6% | 432 → 432 |
| 1024 | total GPU kernel time | 2225.03 | 2228.64 | +0.2% | 15,759 → 15,759 |

One trace per side, so treat the small non-zero rows (`fa_prefill +2.6%`, `dense_q8 +2.6%` at
ubatch 512; the `+0.6%` on the ubatch 1024 down kernel) as unexplained single-sample movement, not as
findings. What the trace is good for is the pair-level attribution and the launch configurations:

| tier | instantiation | LDS | arch VGPR | grid | blocks/CU | base → final |
|---|---|---|---|---|---|---|
| `--ubatch 512` | gate_up `Q11`, `Q9` | 24,576 B | 144, 136 | (4608,192) | ≤1 | identical after the change |
| `--ubatch 512` | gate_up `Q7`, `Q8`, `Q10`; down `Q3`, `Q4` | 24,576 B | 128 | (4608,192) | ≤2 | identical after the change |
| `--ubatch 1024` | gate_up `Q11`, `Q9`; down `Q4` | 32,768 B | 192, 184, 176 | (4608,192) | ≤1 | identical after the change |

(`raw/trace_tiers.txt`; the only field that changes is the tier label — `...,64,4,2>` becomes
`...,64,2,4>`.) So the gain is not occupancy: the same number of blocks per CU with fewer LDS reads
per matrix instruction. And the dispatch counts being identical is what rules out a tier-selection
side effect.

### 5.6 Replication ladder: the `TM = 128` line staged alone (`raw/engine_staged_tm128only_agg.txt`)

The `TM = 128` step is the smaller effect and the one whose static mechanism is missing, so it got a
ladder of its own at `--ubatch 1024`: `b0` base (both tiers at their 4x2 grid), `b1` the shipped
change (both tiers rebalanced), `b2` the `TM = 128` line alone with `TM = 64` left at base, 3
interleaved passes.

| prompt | base pp | both tiers | `TM = 128` only | both - only | base -> `TM = 128` only |
|---|---|---|---|---|---|
| 512 (tier off) | 4109.0 | 4254.8 | 4094.5 | −3.77% | −0.35% |
| 1024 | 4558.8 | 4603.4 | 4605.6 | +0.05% | **+1.03%** |
| 4096 | 4293.8 | 4336.0 | 4332.4 | −0.08% | **+0.90%** |
| 8192 | 4228.6 | 4266.3 | 4263.2 | −0.07% | **+0.82%** |

Three things come out of this grid:

* The `TM = 128` line alone carries +0.82..+1.03% in the cells where its tier runs, reproducing the
  +0.72..+0.92% of the first ladder's `TM = 128` step. Six in-band paired cells across the two
  ladders, all positive.
* `both - only` is −0.07..+0.05% for the deep prompts, so the `TM = 64` line is inert at
  `--ubatch 1024` exactly as the dispatch logic says, and at pp 512, where that tier does run,
  removing it costs 3.77%.
* The same cell that read `+1.21%` for the `TM = 128` step in the first ladder reads −0.35% here. The
  absolute value of a given cell can move ~2% between ladders (different binary sets, different
  build order); paired stages inside one pass do not. Only within-ladder, within-pass deltas are
  comparable - which is why every claim in this study is a paired step, never an absolute tok/s.

## 6. Static evidence

`scripts/dsr_audit.py` on the whole build tree, `raw/dsr_audit_base.txt` vs `raw/dsr_audit_patch.txt`
(`ds_r` = LDS fragment loads feeding matrix ops, `WMMA` = matrix sites):

| stage | instantiation | warps | WMMA | ds_r | g_ld | (ds+g)/W | LDS bytes | VGPR |
|---|---|---|---|---|---|---|---|---|
| gate_up | `Q9` `TM=64` | 4x2 → 2x4 | 64 → 64 | **160 → 128** | 36 → 36 | **3.06 → 2.56** | 24,576 → 24,576 | 134 → 136 |
| gate_up | `Q11` `TM=64` | 4x2 → 2x4 | 64 → 64 | **160 → 128** | 54 → 54 | **3.34 → 2.84** | 24,576 → 24,576 | 142 → 143 |
| gate_up | `Q5..Q8`, `Q10` `TM=64` | 4x2 → 2x4 | 16 → 16 | 40 → 32 | unchanged | −0.50 | 24,576 → 24,576 | +2 |
| down | `Q3`, `Q4` `TM=64` | 4x2 → 2x4 | 16 → 16 | 40 → 32 | 16 → 24, 48 → 56 | 3.50, 5.50 (flat) | 24,576 / 20,480 | +1..+2 |
| gate_up | `Q9`, `Q11` `TM=128` | 4x2 → 2x4 | 128 → 128 | 192 → 192 (no change) | 48, 66 (no change) | 1.88, 2.02 (no change) | 32,768 → 32,768 | 181 → 182, 189 → 191 |
| down | `Q3`, `Q4` `TM=128` | 4x2 → 2x4 | 32 → 32 | 48 → 48 (no change) | 28 → 44, 60 → 76 | 2.38 → 2.88, 3.38 → 3.88 | 32,768 / 24,576 | 146 → 162, 157 → 172 |

Allocation and instruction-class checks:

* `scripts/spill_audit.sh`: **PASS**, 0 SGPR spills, 0 VGPR spills, 0 private segment, 0 stubs, on
  both trees (`raw/spill_audit_{base,patch}.txt`).
* `scripts/wmma_isa_count.sh`: 2,519 `v_wmma_f32_16x16x16_f16` and 0 MFMA matrix ops on both
  trees — the change moves no math and adds no instructions, only how fragments reach them.
* `scripts/sku_audit.sh src/kernels_moe_iq.hip`: 59 kernels, identical LDS (36,928 B) and identical
  0 spills on `gfx1100/1101/1102/1103`, clean compile on `gfx1200/1201`; maxVGPR 189 → 191 on
  RDNA3, from the `TM = 128` line (`raw/sku_audit_iq_{base,patch}.txt`).

## 7. Tried and rejected

**Removing the two `__builtin_amdgcn_sched_barrier(0)` calls inside the IQ fragment loop** (the
same lever the previous study pulled on the NVFP4 MoE loop; sites `:1199` and `:1207`. The other two
`sched_barrier` sites in the file, `:1249` and `:1271`, guard the `storeA`/`store_xor` LDS publish
before `__syncthreads`, and are the IQ analog of the NVFP4 fence this line of work deliberately
keeps.) Measured as its own stage in a 3-pass ladder (`raw/engine_staged_variants_agg.txt`, the
b2 -> b3 step): all 8 cells (2 ubatches x 4 prompt depths) came out inside **-0.11..+0.61%, mean
+0.16%** - at or barely above the ±0.2% harness floor, and flat in the deep-prompt cells. The only
statically visible effect was the cost (`raw/dsr_audit_variants_barrier.txt` against
`raw/dsr_audit_base.txt`, fences removed with the warp grid left at base): on the `TM = 32` tail
tiers VGPR goes 75 -> 149 (`down` Q3), 88 -> 151 (`down` Q4), 114 -> 170 (`gate_up` Q9) and
119 -> 179 (`gate_up` Q11), with no spills and identical LDS. At 256 threads that is about 3
blocks/CU becoming 1 (16,384 VGPR per SIMD), and those tiers run in production as the tail chunk of a
prompt. The fences stay - unlike the previous study's NVFP4 result, where dropping the same hints was
free.

**Rebalancing the `TM = 128` tier on the gate_up stage only** (`IqMoeCfg<128, 2, 4, 64, 4, 2, 128>`,
i.e. leaving the down stage at its base 4x2 grid) — the variant section 3's static table invites,
since the down stage's combined fragment figure rises there. 3 interleaved passes against the shipped
config, 6 cells (`raw/engine_staged_probe_agg.txt`): every cell inside −0.15..+0.21%, i.e. noise. The
trace pair at `--ubatch 1024` (`raw/kernel_trace_probe_ub1024.txt`) says why: the gate_up stage is
unchanged (−0.2%) and the down stage is 1.3% *slower* left at 4x2. The statically worse down profile
of the shipped config costs nothing; both stages stay rebalanced.

**Capping the previous change's new `128x128` dense/QKV3 tier at `M <= 512`.** Its kernel table
showed `dense_q8_wmma_kernel` +1.4% kernel time at `--ubatch 1024` / pp 8192, which reads like a
regression introduced by that tier running at `M = 1024`. Measured as its own stage in the same
ladder (`raw/engine_staged_variants_agg.txt`, the b0 -> b1 step): the cap costs **-0.28% at
ubatch 1024 / pp 4096 and -0.23% at ubatch 1024 / pp 8192**, the two cells it exists to fix, and
-0.23..+0.08% in the rest (mean -0.15% over the 8 cells; at `--ubatch 512` the cap is inert by
construction - `mc = 512` keeps the tier either way - and reads −0.09..+0.17%). The `128x128` tier is
the faster choice at `M = 1024` even though its kernel time is higher. Cap not applied; the claim in
the previous study's table that this row is headroom is withdrawn - kernel time moved, throughput did
not fall.

## 8. Correctness

`scripts/final_checks.sh` on the final tree (`raw/final_checks.txt`,
`raw/selftest_{iq3s,nvfp4}_{base,patch}.txt`):

* clean build, 0 warnings; spill audit PASS; `nib_kernel_test`: **all 9 RDNA3 suites pass** on both
  trees.
* `nib selftest` on both checkpoints: verdict/checksum lines **byte-identical between base and
  final**, and identical to the reference captures committed with the previous study. Prompt +
  decode logit checksums, MTP checksums, sampler chi-square gates: unchanged.

## 9. Where this lever stops

* The IQ MoE pair is still 30.8%/14.6% of prefill at `--ubatch 512` after the change, and it is
  still the largest single item. `(ds+g)/W` is now 2.56 (Q9) and 2.84 (Q11) on gate_up at `TM = 64`,
  against 3.50/5.50 on the down stage, which the change could not improve because the compiler
  traded LDS reads for global loads there. The microbench roofline from the previous study says the
  LDS-read-limited region continues down to about 2, so the next gain on gate_up is small and the
  down stage is where the number is still bad.
* At `TM = 128` the square fragment grid `(FM,FN) = (4,4)` would take loads per site from 0.75 to
  0.5, but it needs `BN = 256` at 8 warps, and `a[128][64] + b[256][64]` is 49,152 B — over the
  per-workgroup LDS limit at the current `BK = 64`. Halving `BK` to 32 brings it to 24,576 B and
  into budget, but `BK` is a structural constant of `TileGemmMoeIqF16` (staging granularity,
  quant-block packing, k-loop trip count), so that is a change to the kernel, not to the dispatch.
* Unexamined and larger than they look in the base trace: `compute_iq_expert_amax` 2.4% (48
  dispatches — 1.26 ms each), `moe_iq_down_wsum` 2.1%, `moe_iq_gate_up_situ` 1.7%,
  `iq_moe_combine_sconv` 1.5%. Together about 8% of IQ prefill, none of it matrix-op-bound.
* The NVFP4-side dense/QKV3 tiers still run at `ds_r / WMMA` 2.3-3.0 at their `128x128` tier and
  are register-bound rather than LDS-bound (192 VGPR, 1 block/CU): see section 9 of the previous
  study, which still ranks first on that checkpoint.

## 10. Conclusion

The warp-grid rebalance transfers from the NVFP4 MoE path to the IQ MoE path, and it transfers
bigger: **the IQ checkpoint gains +3.0..+4.1% prefill at `--ubatch 512` and +0.8..+1.0% at
`--ubatch 1024`, with decode unchanged, output bit-identical, 0 spills and one line of dispatch
config per tier.** The `TM = 64` half of the change is fully explained by fragment traffic (20%
fewer LDS fragment loads per matrix instruction at unchanged occupancy, IQ MoE kernel time
−4.9%/−4.5%). The `TM = 128` half is a measured +0.8..+1.0% with no static mechanism behind it, kept
because two independent ladders put it in that range with every in-band paired cell positive (6/6) and
it covers the `--ubatch 1024` band the first half cannot reach; if it ever has to be bisected, it is a
separate line and a separate commit. Nothing on the NVFP4 checkpoint moves.

## 11. Reproducing

```bash
# staged ladder (base -> TM=64 -> TM=128), IQ checkpoint
MODEL=<deploy>/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf SCRATCH=<work> PASSES=3 MIN_AVAIL_GIB=12 \
  FILES=src/kernels_moe_iq.hip UBATCHES="512 1024" PP_PROMPTS="512 1024 4096 8192" \
  docs/rx7900xt/matrix_roofline_2026-11-28/scripts/engine_staged.sh
python3 docs/rx7900xt/matrix_roofline_2026-11-28/scripts/agg_bench_ab.py <ladder log>

# control: same binaries, NVFP4 checkpoint
MODEL=<deploy>/models/Inkling-2-Mini-NVFP4-23.gguf SCRATCH=<work> PASSES=3 SKIP_BUILD=1 \
  RUN_STAGES="b0 b2" FILES=src/kernels_moe_iq.hip \
  docs/rx7900xt/matrix_roofline_2026-11-28/scripts/engine_staged.sh

# traces, launch configs, statics
BIN=<stage binary> MODEL=<model gguf> UBATCH=512 OUT=<dir> \
  docs/rx7900xt/matrix_roofline_2026-11-28/scripts/trace_ab.sh
docs/rx7900xt/matrix_roofline_2026-11-28/scripts/agg_trace_ab.py <base csv> <patch csv>
python3 docs/rx7900xt/matrix_roofline_2026-11-28/scripts/tier_audit.py <kernel trace csv>
bash scripts/spill_audit.sh
python3 docs/rx7900xt/matrix_roofline_2026-11-28/scripts/dsr_audit.py
bash docs/rx7900xt/matrix_roofline_2026-11-28/scripts/sku_audit.sh src/kernels_moe_iq.hip
SCRATCH=<work> DEPLOY=<deploy> MIN_AVAIL_GIB=12 docs/rx7900xt/matrix_roofline_2026-11-28/scripts/final_checks.sh
MODEL=<IQ3_S gguf> BASE_BRANCH=<the merged matrix change> UBATCHES="1024" PASSES=3 \
  FILES=src/kernels_moe_iq.hip \
  docs/rx7900xt/matrix_roofline_2026-11-28/scripts/engine_staged.sh   # section 5.6
```

Harness scripts live in the previous study's `scripts/` directory; they are shared, not duplicated.
This study adds `raw/` evidence only: the ladders (the main one, the `TM = 128` replication, and the
rejected `gate_up`-only and barrier/dense-cap variant runs), the trace aggregates, the launch-config
table, the static audits and the selftest captures, base and final.
