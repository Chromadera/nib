# `--cache-ram` on the RX 7900 XTX 24 GB (2026-12-03)

Branch `feat/host-ram-prompt-cache` at `2b648ad` vs `main` at `8e22916` (v0.5.1), both built in Docker
(`ghcr.io/ggml-org/llama.cpp:server-rocm-2026-09-02`, `GPU_TARGET=gfx1100`), run with `--network host`
on an otherwise idle card (the other XTX of the host was serving production traffic). Commit hashes
below are those of the branch at run time, before it was rebased onto the current `main`.

- `report.md` / `raw/`: `scripts/cache_ram_bench.sh` with server defaults for 24 GB (q8_0 KV, no sparse
  pages), `Inkling-2-Mini-NVFP4-Mixed.gguf` + MTP + mmproj, `--slots "1 2 4" --cache-ram 4096
  --long-doc-tokens 32000 --repeat 3 --selftest`.
- `../cache_ram_prod-gsq_2026-12-03/`: same script with the production config of this host
  (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, `--slots 4 -c 524288 --kv-type q4_1 --sparse-pages 0
  --ubatch 1024 --cache-ram 14336`, scenarios basic,scale,evict,multi,reason,stall).
- `../cache_ram_quick_2026-12-03/`: the quick subset (`--slots 4`, basic,evict,multi,stall).
- `raw/engine-level/`: `nib bench` (3 alternating runs per build), build logs, spill audits, and
  `nib selftest --slots 2|4` on both builds.

## Engine level: no regression

`nib bench -m NVFP4-Mixed -c 65536 -d 0,8192,32768 -p 512 -n 128 -r 3` (q8_0 default), `--cache-ram` off:

| depth | pp512 `main` (3 runs) | pp512 PR (3 runs) | tg128 `main` | tg128 PR |
|---:|---:|---:|---:|---:|
| 0 | 4890 / 4850 / 4850 | 4824 / 4851 / 4840 | 135.7 / 135.0 / 135.4 | 135.3 / 135.1 / 135.0 |
| 8192 | 4343 / 4312 / 4314 | 4315 / 4321 / 4322 | 125.5 / 129.8 / 130.3 | 130.2 / 129.9 / 129.8 |
| 32768 | 3659 / 3663 / 3662 | 3673 / 3666 / 3656 | 121.2 / 120.8 / 121.2 | 121.1 / 120.9 / 120.8 |

Differences are within run-to-run noise (`bench-{base,pr}-{1,2,3}.txt`).

## Selftest

- `--slots 1`: exit 0; prefill-vs-decode cos_sim 0.99998; all four snapshot cases bit-exact.
- `--slots 2` and `--slots 4`: **exit 3**, from
  `[FAIL] dspark draft_nslot(2) mismatch (perm=1 md_perm=0, wmma_match=12/14, max |d(conf)|=0.0236747)`.
  **Pre-existing in `main` 8e22916**: identical line and exit code (`selftest-base-slots{2,4}.txt` vs
  `selftest-pr-slots{2,4}.txt`). It is the multi-slot DSpark drafter check added in v0.5.1, not this
  branch. Every slot-snapshot case (s0, s1, s3) is bit-exact in both slot counts.

## HTTP results (highlights)

- Functional (`basic`), `mm`, `reset`, `stress`: all 200, all answers from context, `stress` 8/8
  identical to the solo reference in every round.
- Decode throughput unchanged by `--cache-ram`: 135.8 tok/s with 1 stream, 56.4 per stream (212 aggregate)
  with 4; MTP active with 2-4 streams.
- 6k context evicted then resumed: 1.42 s cold vs 127-132 ms restored; 32k (`stall-long`): 7.9-8.7 s vs
  156-169 ms. Extra inter-token gap on the streaming slots: +47-96 ms on the evicting request, +25-67 ms
  on the restore.
- Production config (GSQ IQ3_S, 4x131K, q4_1): 6k restore 90-98 ms vs 1.36 s cold, 0 failures, offload
  27.7 ms / restore 11.7 ms avg.

## Findings to address or document in the PR

1. **A restored slot decodes without MTP** (`MTP on restored turn: False` in `evict`, and `MTP False` on
   the `reason` turn that lands on another slot). `restore_host_entry` clears
   `drafter_slot_sync_[c]` and the drafter only resyncs on a cold prefill of that slot. In production on
   this host (v0.5.0-based build, ~90 % cache hits) this kept MTP off for most requests: median decode of
   MTP requests 124-147 tok/s vs 39-93 without. Suggest re-priming the slot's drafter with the restored
   tail (draft ctx 8192) after a restore or prompt-end rewind.
2. **Sizing note (not a bug).** `multi-long` with `--cache-ram 4096`: 8 conversations of 32k (roughly
   1 GiB each at q8_0) round-robin over a 4 GiB budget, so LRU evicts each entry before its next turn:
   0 tokens restored and ~100 ms slower than off, because the offloads (67 ms avg) are still paid.
   Expected; the docs should state the rule budget >= active conversations x per-conversation size.
   With an adequate budget it works on long contexts: production on this host (14 GiB, q4_1, 4x131K,
   real 60-80k agent conversations, 6f7552b) showed 15 entries, 1010 offloads, 637 + 43 prompt-end
   hits, 350 evictions, 0 failures, offload 37.5 ms / restore 61.5 ms avg.
3. The selftest exit 3 above should be noted as pre-existing so reviewers do not attribute it to the branch.
