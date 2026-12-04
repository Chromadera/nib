# RX 7900 XT — MTP on conversations restored from the host cache (2026-12-04)

The `server: keep MTP on conversations restored from the host cache` commit measured on the 20 GB
RX 7900 XT, same environment as `../cache_ram_2026-12-03/` (`environment.txt`). Only what changes with
the commit is re-run: every server configuration in this folder has `--cache-ram` on. With the cache
off the commit changes nothing, so the cold numbers, the 1 / 2 / 4-stream throughput, the multi-arch
spill audit and the `nib bench` comparison with `main` are those of `../cache_ram_2026-12-03/`.

- `report.md` / `raw/`: `scripts/cache_ram_bench.sh --no-cache-off --slots "1 2 4" --cache-ram 4096
  --long-doc-tokens 32000 --selftest`, scenarios basic, evict, multi, reason, stress, stall, mm, reset.
- `raw/speedtest/`: decode speed of restored turns, previous build vs this branch, with the `convtest.py`,
  prompts and shape of the RX 7900 XTX speed test (`docs/rx7900xtx/cache_ram_prod-gsq_mtp-restore_2026-12-03/`). `speedtest-<tag>.serverlog.txt` has the
  per-request server lines the speeds are read from; `speedtest-summary.py` tabulates them.

## What changes (`--cache-ram` on)

| | `../cache_ram_2026-12-03/` | this branch |
|---|---|---|
| `evict`: MTP on the restored turn (slots 1 / 2 / 4) | False | True |
| `reason`: turn that lands on another slot via the prompt-end key | MTP False, 56 ms | MTP True, 58 ms |
| `multi` / `multi-long`: restores that keep MTP | - | 9 / 9 and 17 / 17 (`mtp_restores`) |
| `stress`: answers identical to the conversation run alone | 24/24 | 24/24 |
| host cache failures | 0 | 0 |

Functional checks (`basic`), `mm` and `reset` pass as before.

## Cost (`--cache-ram` on; slots 1 / 2 / 4)

| | before | now |
|---|---|---|
| `evict`: prompt phase of the restored turn (6k) | 109 - 114 ms | 125 - 127 ms |
| `multi`: turn 2 after eviction (6k) | 93 - 103 ms | 101 - 108 ms |
| `multi-long`: turn 2 after eviction (32k) | 128 - 134 ms | 135 ms |
| `stall`: extra gap on the other slots when restoring (6k) | 13 - 15 ms | 13 - 27 ms |
| `stall-long`: extra gap when restoring (32k) | 41 - 42 ms | 61 - 66 ms |
| offload, avg (`multi-long`) | 43 - 46 ms | 45 - 48 ms |
| prompt-end checkpoint save, avg | 2.5 - 2.6 ms | 5.6 - 5.7 ms |
| host RAM after `multi` (7 entries of 6k) / `multi-long` (8 x 32k) | 1235 / 3261 MiB | 1586 / 3612 MiB |

About 40 - 50 MiB more host RAM per conversation: two drafter checkpoints of ~22 MiB each, counted
against `--cache-ram`.

## Decode speed of restored turns (`raw/speedtest/`)

Six conversations of 16 - 18k tokens, round-robin on slot 0, three rounds with 350-token answers,
`--slots 4 --cache-ram 8192`; rounds 2 and 3 are 12 host-cache restores. `base` is the build of the
five feature commits (the one of `../cache_ram_2026-12-03/`), `patched` is this branch.

| restored turns, answers > 100 tokens | n | mean tok/s | median | min | max | with MTP |
|---|---:|---:|---:|---:|---:|---:|
| `base` (no MTP after a restore) | 12 | 112.1 | 112.1 | 111.7 | 112.2 | 0 / 12 |
| `patched` (MTP after a restore) | 12 | 108.0 | 97.6 | 80.1 | 156.3 | 12 / 12 |

Cold turns of round 1, with MTP in both builds: 82.0 and 81.8 tok/s.

Without MTP a restored turn decodes at a flat 112 tok/s. With MTP the speed follows the draft
acceptance: the six turns of round 2 (a summary) run at 80 - 118 tok/s, five of them 19 - 28 % below
plain decode, and the six turns of round 3 (an expansion) at 89 - 156 tok/s, three of them 16 - 39 %
above it. On this content, English prose of 1851 summarised in Spanish, the mean is 4 % lower than
without MTP and the median 13 %. The same test on the RX 7900 XTX
with Spanish text gave +8 % on the mean (5 of 11 turns slower), and the production traffic of that
host ran at 124 - 147 tok/s with MTP against about 90 without. The commit makes a restored turn behave
like a cold turn of the same conversation, which always had MTP; whether that is faster depends on the
content, not on the cache.

The source text differs from the XTX run: `melville-moby_dick.txt` from NLTK's Gutenberg corpus
(`https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip`). Only
timings and token counts are stored.

## Build, selftest, kernel test at this commit

- Build: 23 warnings, all the `-Wdangling-reference` ones of `gguf_loader.cpp` that `main` prints too;
  the `main.cpp` format warning is gone with upstream `a017871`.
- `nib selftest -m <model> --mtp <drafter> --slots 1 | 2 | 4`: exit 0, slot-snapshot gate 4/4 and 8/8
  bit-exact (`raw/selftest-slots*.txt`).
- `nib_kernel_test`: all 10 RDNA3 suites pass.

## Not done

- No run on real traffic on this card, and no DFlash 2 drafter.
