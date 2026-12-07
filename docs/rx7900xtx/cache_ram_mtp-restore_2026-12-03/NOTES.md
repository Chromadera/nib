# `--cache-ram` with MTP on restores: full run on the RX 7900 XTX 24 GB (2026-12-03)

The run of `../cache_ram_2026-12-03/` repeated with the drafter-restore patch on top (`server: keep
MTP on conversations restored from the host cache`): `scripts/cache_ram_bench.sh` with the server
defaults for 24 GB (`q8_0` KV, no sparse pages), `Inkling-2-Mini-NVFP4-Mixed.gguf` with MTP and
mmproj, `--slots "1 2 4" --cache-ram 4096 --long-doc-tokens 32000 --repeat 3 --selftest`.

`report.md` and `raw/` only. The comparison against the run without the patch, the production-config
run and the selftest notes are in `../cache_ram_prod-gsq_mtp-restore_2026-12-03/NOTES.md`. With
`--cache-ram 4096`, eight 32k-token conversations at `q8_0` do not fit the budget: see the sizing note
in `../cache_ram_2026-12-03/NOTES.md`.
