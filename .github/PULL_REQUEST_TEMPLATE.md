## Summary
- What does this PR change and why?
- Related issue (if any): Closes #

## Verification
Please check what you ran locally (and note GPU / ROCm / compiler versions):
- **Hardware / ROCm:** _(e.g. RX 7900 XTX `gfx1100` or RX 9070 XT `gfx1201`, ROCm 7.2.4, `hipcc --version`, `amd-smi`, Linux kernel)_
- [ ] Clean build with **0 compiler warnings** (`cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)`)
- [ ] `./build/nib_kernel_test` passes
- [ ] `./build/nib selftest -m <model.gguf> --mtp <models/dflash2|models/mtp.safetensors> --slots 4` passes (Gates A–G; add `--fp8-prefill` on RDNA4 / `--prism-overlay` if applicable)
- [ ] If `.hip` kernels changed: `./scripts/spill_audit.sh` passes (**0 SGPR/VGPR spills, 0 private bytes, 0 hollow stubs** across `gfx1100;gfx1101;gfx1151;gfx1200;gfx1201`, 0 new spills on `gfx1102;gfx1103;gfx1150`)
- [ ] If scheduler / server / KV cache changed: verified single-slot (`--slots 1`) and concurrent multi-slot (`--slots 4`+, including MTP & multimodal if applicable)

## Performance / Behavior Notes
_(Optional: reproducible before/after tok/s, TTFT, VRAM delta, or behavioral edge cases on shipping ROCm.)_
