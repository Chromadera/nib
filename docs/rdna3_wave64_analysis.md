# RDNA3 Wave32 vs Wave64 — Static Check & Assessment

**Status:** Static analysis document — **no experiments run, no code changed, no tests executed**
**Branch / version at time of writing:** `opt-moe-iq-lds-rdna3` · v0.5.2 · commit `0d716b9` (clean working tree)
**Scope:** Whether nib's RDNA3 kernels run in wave64 mode and whether wave64 would improve decode performance.

> **How to read this document.** Verified facts are marked `[verified: repo line / ISA]`. The ISA figures come from disassembling the actual built object (`build/kernels_core.o`, embedded gfx1100 ELF) — not from any measured run. Nothing in this document is a measured performance number. Wave64 is an **untested hypothesis** and is explicitly not endorsed below.

---

## 1. Verdict

**nib's RDNA3 kernels are compiled and run in wave32 mode.** Not wave64, not a mix.

Evidence, three independent sources:

### 1.1 Source — no wave64 construct exists anywhere

`grep` over `src/`, `include/` (*.hip / *.h / *.hpp / *.cpp):

- Zero hits for `wavefront_size`, `amdgpu_wavefront_size`, `Wave64`, `wave64`, `wave_size`, `Wave 64`.
- The arch header pins wave32 explicitly: `include/nib_arch.h:75` sets host `warp_size = 32`; `include/nib_arch.h:38` defines `NIB_ARCH_RDNA3_1024_VGPR` for the 2/3-file-per-SIMD parts; `include/nib_arch.h:59-61` defines `NIB_RDNA3_VGPR_CAP(n)` as `__attribute__((amdgpu_num_vgpr(n)))`, "tuned for RDNA3's 512-VGPR/SIMD occupancy grid".
- The whole kernel suite is written wave32-by-design: `wave32_fwht_128_float4` / `wave32_topk8_128` in `kernels_core.hip`, `kernels_decode_fused.hip`, `kernels_fa_decode_v3.hip`, `kernels_fa_relbias.hip`, `kernels_sparse_global.hip`; `wave32_fwht_128_float4` cloned in `kernels_fa_relbias.hip:54`, `kernels_sparse_global.hip:58`, `kernels_vision.hip:191`; header comments in `kernels_vision.hip:2`, `kernels_gemv_soa.hip:3`, `kernels_moe_v3.hip:3` ("gfx1100 / RX 7900 XTX, Wave32, 96 CU, 960 GB/s GDDR6"), `kernels_dflash2_mtp.hip:1` ("Wave32 HIP") all state wave32.
- 293 explicit width-32 `__shfl_xor(v, off, 32)` call sites, plus the exec-mask/sync infrastructure they sit on (~1,020 `__shfl|__syncthreads|__sync_warp` sites total) — e.g. `kernels_moe_v3.hip:218`, `kernels_vision.hip:476/508`, `kernels_gemv_soa.hip:164`, `kernels_wmma_fp8_rdna4.hip:593` — with 32-lane full-wave FWHT/top-k semantics baked in.

### 1.2 Build flags — no wave-size flag

`CMakeLists.txt:63-85` compiles every HIP object with:

```
hipcc -O3 -fPIC --offload-arch=<gfx1100;gfx1101;gfx1151;gfx1200;gfx1201> -std=c++17 -Wall … -c <hip_src> -o <obj>
```

No `-mwavefrontsize64` / `-mno-wavefrontsize64`, no `amdgpu_wavefront_size` attribute. `build/CMakeCache.txt` confirms the local build is `GPU_TARGET=gfx1100`.

**Toolchain note (verified):** this toolchain — ROCm 24.0.0git, `amdclang 24.0.0git` (`/opt/rocm/core-10.2/bin/amdclang`) — **ignores the `amdgpu_wavefront_size` attribute** (compiles with `unknown attribute 'amdgpu_wavefront_size' ignored`). The only working per-compile wave64 control is the compile-time flag `-mwavefrontsize64` (also `-mno-wavefrontsize64`), which appears nowhere in nib's build.

### 1.3 ISA — the built binary runs 32-lane

Extracted the embedded gfx1100 ELF from `build/kernels_core.o` (`.hip_fatbin` → `.hipFatBinSegment` container → `dd` skip 4096) and disassembled with ROCm's `llvm-objdump`:

- Total disassembly: **58,393 lines**
- `exec_64` / `exec64` instructions: **0**
- `exec_lo` / `exec_lt` (32-bit exec mask) instructions: **3,061**

That is conclusive for the built binary: no wave64-mode code exists in the gfx1100 view.

---

## 2. Does wave64 help decode? Static assessment — likely not, possibly harmful

### 2.1 Decode is VRAM-bandwidth-bound

Decode streams ~`1.02 G` MoE weights/layer × 24 layers from VRAM per token; wave width changes the *shape* of the execution, not the bytes streamed. The tg128 ceiling never moves from wave mode.

### 2.2 Wave64 halves the waves per block — wrong direction for latency hiding

Concrete launch shapes at decode (`kernels_moe_iq.hip:1541-1552`, `kernels_decode_fused.hip`, `kernels_gemv_soa.hip`):

| Kernel | Grid / block (wave32) | In wave64 mode |
|---|---|---|
| IQ gate_up | `<<<dim3(72, TOP_K), 128>>>` → 576 blocks × 4 wave32 | 576 blocks × 2 wave64 |
| IQ down | `<<<288, 256>>>` → 288 blocks × 8 wave32 | 288 blocks × 4 wave64 |
| NVFP4 GEMV (32–128-thread shapes) | e.g. one wave32 per expert/token | half-masked wave64s or 2–4 wave64s |

Every block runs half as many waves per SIMD for identical per-lane work — fewer in-flight waves per SIMD is strictly worse for latency hiding in a memory-latency-bound kernel.

### 2.3 The RDNA3 VGPR/occupancy grid is wave32-tuned

- `NIB_RDNA3_VGPR_CAP(n)` caps are tuned for the **512-VGPR/SIMD** wave32 occupancy grid (`include/nib_arch.h:44-45`).
- gfx1102/1103/1150 (2/3-file-per-SIMD parts) use `NIB_ARCH_RDNA3_1024_VGPR` scaling.
- Under wave64, the same VGPR budget buys the same *lanes* of work but with half the waves — the caps' occupancy math breaks, and you'll expect spills or occupancy loss. **This is the concrete reason wave64 is not a drop-in improvement.**

### 2.4 Correctness risk, not just perf

293 width-32 `__shfl_xor(v, off, 32)` sites, plus the exec-mask/sync infrastructure (~1,020 total `__shfl|__syncthreads|__sync_warp` call sites) (FWHT, topk, online softmax, cross-lane reductions) bake 32-lane full-wave visibility into the algorithm. Under wave64 they still *run* (width-32 shuffles within half-waves), but every kernel needs re-verification (`nib_kernel_test`, selftest Gates A–G) — that is not a free change.

---

## 3. What to check first if wave64 is still worth testing

Static/cheap, no GPU involved — in order:

1. **Grep/ISA audit** (done — see §1).
2. **Scratch-build the HIP objects with `-mwavefrontsize64`** — compile-time flag only (the attribute is ignored), **no repo changes** — and run `./scripts/spill_audit.sh` (static, no GPU). **If spills appear or the audit regresses, stop.**
3. Only if the spill audit is clean: GPU bench (`nib bench` IQ3_S / NVFP4 at `pp512/tg128, d=0,8192,32768`) — needs GPU time and is out of scope here.

Do **not** repeat this exercise against the RDNA4 FP8 prefill kernels — they are for the WMMA-heavy prefill path, not decode.

---

## 4. Honest gaps

- No measured performance number appears anywhere in this document. Wave64 could plausibly improve ALU-heavy/scheduling-sensitive kernels in a lab setting; it has not been measured on this setup and no such number is claimed.
- The ISA sweep above used the gfx1100 embedded ELF from the built `kernels_core.o`. The other embedded archs (gfx1101/1151/1200/1201) were not independently swept; the ROCm LLVM default and the absence of any wave-mode flag strongly imply identical mode, but that's inference, not an independent measurement.
- Exact `INKLING_FP8_MIN_M` default and FA v2/v3/v4 grid constants were not re-pinned for this note.

**Bottom line:** wave32 is the correct answer for nib's current decode kernels. If you want to test wave64, the spill audit is the cheapest gate; the GPU bench is where the claim would live.
