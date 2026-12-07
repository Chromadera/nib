#!/usr/bin/env python3
"""Summarize speedtest-restore server logs: decode speed of the restored turns (rounds 2-3, the last
12 requests), MTP flag, and the host cache counters.  usage: speedtest-summary.py TAG=log.txt [TAG=health.json ...]"""
import json, re, statistics, sys

logs = [a for a in sys.argv[1:] if "=" in a and a.endswith(".txt") and "serverlog" in a]
healths = [a for a in sys.argv[1:] if "=" in a and a.endswith(".json")]
rx = re.compile(r"\[serve\] chat sync \[s(\d)\] \| prompt=(\d+) \(cached=(\d+), (\d+) ms\) \| gen=(\d+) in (\d+) ms \(([\d.]+) tok/s(, MTP)?\)")
for arg in logs:
    tag, path = arg.split("=", 1)
    rows = []
    for line in open(path, errors="replace"):
        m = rx.search(line)
        if m:
            rows.append({"slot": int(m.group(1)), "prompt": int(m.group(2)), "cached": int(m.group(3)), "prompt_ms": int(m.group(4)),
                         "gen": int(m.group(5)), "tps": float(m.group(7)), "mtp": bool(m.group(8))})
    n = len(rows)
    first = n // 3 if n % 3 == 0 else n // 3
    restored = rows[first:]
    long_answers = [r for r in restored if r["gen"] > 100]
    tps = [r["tps"] for r in long_answers]
    print("== %s: %d requests (%d cold, %d after a host restore)" % (tag, n, first, len(restored)))
    print("   restored turns with answers > 100 tokens: n=%d  decode tok/s mean %.1f  median %.1f  min %.1f  max %.1f  | with MTP: %d/%d"
          % (len(tps), statistics.mean(tps) if tps else 0, statistics.median(tps) if tps else 0, min(tps) if tps else 0, max(tps) if tps else 0,
             sum(1 for r in restored if r["mtp"]), len(restored)))
    print("   restored turns: cached tokens min %d / prompt tokens max %d  | prompt phase mean %.0f ms"
          % (min(r["cached"] for r in restored) if restored else 0, max(r["prompt"] for r in restored) if restored else 0,
             statistics.mean([r["prompt_ms"] for r in restored]) if restored else 0))
    cold = rows[:first]
    if cold:
        print("   cold turns (round 1): decode tok/s mean %.1f, with MTP %d/%d" % (statistics.mean([r["tps"] for r in cold]),
              sum(1 for r in cold if r["mtp"]), len(cold)))
for arg in healths:
    tag, path = arg.split("=", 1)
    hc = (json.load(open(path)).get("host_cache") or {})
    keys = ("enabled", "budget_mib", "entries", "used_mib", "shadow_mib", "offloads", "hits", "hit_tokens", "prompt_end_hits",
            "mtp_restores", "incremental_offloads", "evictions", "failures", "offload_ms_avg", "restore_ms_avg",
            "checkpoint_saves", "checkpoint_save_ms_avg", "checkpoint_rewinds", "checkpoint_mib")
    print("== %s /health host_cache: %s" % (tag, json.dumps({k: (round(hc[k], 2) if isinstance(hc.get(k), float) else hc.get(k)) for k in keys if k in hc})))
