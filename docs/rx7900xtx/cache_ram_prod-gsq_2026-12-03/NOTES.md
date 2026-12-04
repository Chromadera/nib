# `--cache-ram` under the production configuration of the host, RX 7900 XTX 24 GB (2026-12-03)

`scripts/cache_ram_bench.sh --slots 4` on the branch before the drafter-restore patch, with the
serving configuration of this host: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, `-c 524288 --kv-type q4_1
--sparse-pages 0 --ubatch 1024`, `--cache-ram 14336`, scenarios basic, scale, evict, multi, reason and
stall. `report.md` and `raw/` only; the findings are summarized in `../cache_ram_2026-12-03/NOTES.md`.
