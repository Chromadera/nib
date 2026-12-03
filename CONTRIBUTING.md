# Contributing to Nib

Thanks for your interest in contributing to **Nib**! Nib is a focused, zero-framework C++17 / HIP inference engine for **Inkling 2 Mini** across AMD **RDNA 3 (`gfx1100`–`gfx1103`)**, **RDNA 3.5 (`gfx1150`, `gfx1151`)**, and **RDNA 4 (`gfx1200`, `gfx1201`)** where correctness, predictable VRAM, minimal dependencies, and zero-spill GPU performance matter.

## Building Locally

```bash
# Single target (default: gfx1100; e.g. gfx1101, gfx1151, gfx1200, gfx1201)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/nib --version

# Multi-arch fatbin (builds both `nib` and `nib_kernel_test`)
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGPU_TARGET="gfx1100;gfx1101;gfx1151;gfx1200;gfx1201"
cmake --build build -j$(nproc)
```

> **ROCm / Ubuntu 24.04 note:** On Ubuntu 24.04 toolchains with ROCm 7.2.4, pass `-DCMAKE_EXE_LINKER_FLAGS="-no-pie"` if clang emits non-PIE HIP host stubs.

## Engineering Invariants

Before opening a pull request, please keep these core invariants in mind:

1. **Zero compiler warnings** on both `hipcc` (`.hip`) and C++ (`src/*.cpp`).
2. **Zero GPU register spills & zero hollow stubs (shipping ROCm compatibility):**
   - Any change to `src/*.hip` must pass `./scripts/spill_audit.sh` across multi-arch builds:
     - `gfx1100`, `gfx1101`, `gfx1151`, `gfx1200`, and `gfx1201` must report **0 SGPR spills, 0 VGPR spills, 0 private bytes, and 0 hollow stubs**.
     - `gfx1102`, `gfx1103`, and `gfx1150` must introduce **0 new spills**.
   - **Watch ROCm compiler differences and occupancy cliffs:** Shipping **ROCm 7.2.4 / AMD clang 22** allocates registers differently from newer nightlies (e.g., HIP 7.16 / clang 24) and can push tight kernels (`kernels_decode_fused.hip`, `gemv_fdot2_mrows_kernel`, `verify_gemv_mrows_kernel`, or 12-bit PRISM v3 `16,384 B` LDS occupancy) over a spill or occupancy cliff. Inspect `maxVGPR`, `maxSGPR`, and `maxLDS` in `spill_audit.sh`, and validate performance claims on shipping ROCm 7.2.4.
3. **WGP-aware co-residency (small-GPU safe):**
   - Never hardcode 96-CU / 48-WGP (`RX 7900 XTX`) assumptions. Kernels and occupancy guards must remain deadlock-free from 48-WGP down to small GPUs — RX 9060 XT / RX 7600 (16 WGP), Strix Halo `gfx1151` (20 WGP), 890M (8 WGP), and 780M (6 WGP).
   - Preserve the proven `cap = 3` co-residency ceiling and 48-block Kernel A grid on `kernels_decode_fused.hip`'s 288-thread cooperative spin-barriers; do not raise `hw_cap` above `3` without thorough hardware/simulated deadlock testing. Use `./scripts/sim_gpu.sh` when testing lower-CU or tighter-VRAM profiles.
4. **Lossless parity across quants, backends, and speculative decoding:**
   - Run `./build/nib_kernel_test` (RDNA 3 & RDNA 4 suites) and `nib selftest --mtp ... --slots 4` (Gates A–G) to confirm prefill/decode parity, GPU sampler chi-square/batch tests, solo MTP on any slot (`0..n_slots-1`), and unified multi-slot speculative decoding (`B = 2..4`) across both **DFlash 2** and **DSpark** (canonicalized slot-ID-independent HIP graphs, zero-recapture `commit_slot`, and `B >= 5` `decode_batch` fallback with synced drafter KV rings).
   - MoE, verify, attention, and prefill changes must stay compatible across **NVFP4 (`Mixed` / `23` / `All`)**, **PRISM v3 (`VQ4 + LDLQ`)**, **GSQ-RCO (`IQ2` / `IQ3` / `Q2_K`)**, **1M Quest sparse attention**, and **RDNA 4 `--fp8-prefill` / `--ubatch 1024`** (`selftest --fp8-prefill` on `gfx1200`/`gfx1201`).
5. **Concurrent slot & shared-buffer isolation:**
   - Multi-slot changes (`--slots 2..8`) must keep per-slot KV, elastic multi-segment spans, SWA rings, short-conv histories, Quest sparse metadata, per-slot drafter states, and transient shared scratch (such as the aliased single-arena `VisionEncoder` workspace) isolated across interleaved prefill/decode ticks.
6. **Lightweight, stateless design:**
   - Keep Nib fast, self-contained, and minimal-dependency. Do not persist user prompts/completions to disk by default, and avoid vendoring large third-party libraries (such as SQLite amalgamations or heavy runtime frameworks).

## Verification Checklist

```bash
# 1. Clean build (0 warnings)
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGPU_TARGET="gfx1100;gfx1101;gfx1151;gfx1200;gfx1201"
cmake --build build -j$(nproc)

# 2. Kernel spill & hollow-stub audit (required if any src/*.hip changed)
./scripts/spill_audit.sh

# 3. Standalone RDNA3 / RDNA4 kernel test suite
./build/nib_kernel_test

# 4. End-to-end engine, GPU sampler & solo/multi-slot MTP selftest (Gates A–G)
#    Test DSpark (models/mtp.safetensors) and/or DFlash 2 (models/dflash2);
#    add --bench-mtp for speed checks, --fp8-prefill on RDNA4, or --prism-overlay for PRISM v3
./build/nib selftest -m models/Inkling-2-Mini-NVFP4-Mixed.gguf \
  --mtp models/dflash2 --slots 4 --bench-mtp
```

For `src/server.cpp` or scheduler changes, also test live HTTP traffic under both `--slots 1` and `--slots 4` (text, tool calls / SSE streaming, concurrent multi-slot MTP, and multimodal `--mmproj` when relevant).

## Pull Request Process

- **Keep PRs focused and rebased on `main`:** Target a single bug fix, feature, or optimization per PR. Split large multi-feature branches into independent, reviewable PRs rather than bundling unrelated changes together.
- **No fork rebranding:** Do not change project branding, `NIB_VERSION`, clone URLs, or `README.md` headers in PRs intended for upstream.
- **Allow maintainer edits:** Keep **"Allow edits by maintainers"** enabled when opening PRs from a fork so small edge-case or hardening fixes can be pushed cleanly on top of your commit(s) while preserving your authorship.
- **Include environment & reproducible numbers:** Include `amd-smi` output, `hipcc --version`, Linux kernel version, exact `cmake` / `nib` flags, and reproducible before/after measurements (tested on shipping ROCm `7.2.4` when claiming kernel speedups).
- **Align early on large changes:** For major architectural changes or new GPU targets, open an issue first to agree on the approach before investing heavy kernel work.
