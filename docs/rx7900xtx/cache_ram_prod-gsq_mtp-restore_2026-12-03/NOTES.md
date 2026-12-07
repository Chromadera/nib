# MTP on conversations restored from the host cache (2026-12-03, RX 7900 XTX 24 GB)

Patch `42b7930` on top of `2b648ad` (`feat/host-ram-prompt-cache`): every slot keeps a drafter
checkpoint of its prompt end (it was slot 0 only) and each host cache entry stores the slot's drafter
state at its end and at its prompt end; `restore_host_entry` and the prompt-end rewind restore it into
the target slot. Only `src/server.cpp` changes. `/health` `host_cache` gains `mtp_restores`. Commit hashes
below are those of the branch at run time, before it was rebased onto the current `main`.

- This directory: `scripts/cache_ram_bench.sh` with the production config of the host
  (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, `--slots 4 -c 524288 --kv-type q4_1 --sparse-pages 0
  --ubatch 1024 --cache-ram 14336`), all scenarios, `--long-doc-tokens 32000 --repeat 3 --selftest`.
- `../cache_ram_mtp-restore_2026-12-03/`: the PR's full run (NVFP4-Mixed, server defaults, slots 1/2/4,
  `--cache-ram 4096`) with the patch; compare with `../cache_ram_2026-12-03/` (same run, `2b648ad`).
- `raw/speedtest/`: 6 conversations of ~24k tokens, round-robin on 4 slots, 3 rounds, 350-token answers,
  production config, `2b648ad` (`base`) vs patch (`patched`).
- `raw/engine-level/selftest-{base,pr,mtprestore}-slots4.txt`: `nib selftest --slots 4` with the GSQ
  model on `main` 8e22916, `2b648ad` and the patch.

## What changes

| | `2b648ad` | patch |
|---|---|---|
| `evict`: MTP on the restored turn (slots 1/2/4, both configs) | False | True |
| `reason`: turn that lands on another slot via the prompt-end key | MTP False | MTP True |
| speedtest: host restores that keep MTP | 0 / 12 | 12 / 12 |
| `stress`: identical to the solo reference | 8/8 | 8/8 |
| host cache failures | 0 | 0 |

`scale` (no cache activity) is unchanged: 135.7 tok/s with 1 stream, 56.2 per stream with 4 (NVFP4).

## Cost

| | `2b648ad` | patch |
|---|---|---|
| prompt-end checkpoint save, avg (speedtest, prod config) | 4.6 ms | 10.2 ms |
| offload, avg (speedtest, prod config) | 36.8 ms | 42.5 ms |
| prompt phase of a restored 24k turn (speedtest) | ~103 ms | ~115 ms |
| `evict` restored turn, 6k, NVFP4 slots 4 | 132 ms | 154 ms |
| `multi` turn 2 after eviction, 6k, NVFP4 slots 4 | 111 ms | 119 ms |
| `stall` restore: extra inter-token gap on the other slots (6k / 32k, NVFP4) | 25 / 62 ms | 47 / 78 ms |
| host RAM after `multi` (8 entries of 6k, NVFP4) | 2061 MiB | 2412 MiB (~44 MiB per entry) |

## Decode speed of restored turns (speedtest, prod config, ~24k context, answers > 100 tokens)

| | n | mean | median | min | max |
|---|---:|---:|---:|---:|---:|
| `2b648ad` (no MTP after restore) | 11 | 102.8 | 102.8 | 102.4 | 103.1 |
| patch (MTP after restore) | 11 | 110.8 | 102.0 | 94.7 | 150.1 |

The gain depends on the draft acceptance of the content: summarising prose gives +8 % on average and
5 of 11 turns were slower with MTP than without (95-97 vs 103 tok/s). Not measured on real agent/code
traffic, where MTP requests on this host ran at 124-147 tok/s vs ~90 without. With temperature 0 the
MTP and non-MTP paths do not produce identical text (pre-existing numerics of the MTP path); with the
patch more turns take the MTP path.

## Production-config results with the patch (4 x 131K, `--cache-ram 14336`)

| scenario | cache off | cache on |
|---|---|---|
| `evict` 6k, turn after eviction | 1382 ms | 121 ms (MTP) |
| `multi` 8 x 6k, turn 2 | 1374 ms | 97 ms |
| `multi-long` 8 x 32k, turn 2 | 7610 ms | 121 ms (17 restores, offload 39.7 ms, restore 20.6 ms avg) |
| `mm` image conversation after eviction | 1432 ms | 92 ms |
| `reason` on another slot | 1422 ms | 60 ms (MTP) |
| `stress` round 2, TTFT mean | 7884 ms | 471 ms |
| `stall-long` extra gap on other slots (evict / restore) | 0 / 206 ms | 91 / 61 ms |

## Selftest

- NVFP4-Mixed (`../cache_ram_mtp-restore_2026-12-03/raw/selftest-slots*.txt`): slots 1 exit 0; slots 2
  and 4 exit 3 from the same `dspark draft_nslot(2) mismatch` as `main` (see `../cache_ram_2026-12-03/NOTES.md`).
- GSQ IQ3_S, `--slots 4`: exit 3 with 124 `[FAIL] m=N row R: logits differ (max |d| ~ 0.003-0.006)`
  lines on all three builds, `main` 8e22916 included: pre-existing with this model, not from the branch
  or the patch. The 8 slot-snapshot cases pass on `2b648ad` and on the patch.

## Not done

- No run on real traffic. No dedicated selftest case for the drafter checkpoint in a host entry (the
  evidence is the HTTP scenarios above).
- DFlash 2 drafter path not exercised (this host uses DSpark).
