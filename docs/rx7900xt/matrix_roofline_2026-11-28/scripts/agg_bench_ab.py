#!/usr/bin/env python3
"""Aggregate the staged paired `nib bench` A/B log into the NOTES.md delta tables.

Input is the raw log (scripts/engine_staged.sh output): blocks that start with
`--- pass<N> ubatch<U> pp<P> <stage> <timestamp>` followed by the engine's own markdown
row `| depth | pp<P> (tok/s) | tg8 (tok/s) |`. Stages are the branch's launch-config
steps in order (b0 = branch base, b1..bN = each subsequent change).

    scripts/agg_bench_ab.py raw/engine_staged.txt
"""
import collections
import re
import statistics
import sys

BLOCK = re.compile(r"^--- pass(\d+) ubatch(\d+) pp(\d+) (\w+) ")
ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*([\d.]+)\s*±\s*([\d.]+)\s*\|\s*([\d.]+)\s*±")

pp_runs = collections.defaultdict(lambda: collections.defaultdict(list))
tg_runs = collections.defaultdict(lambda: collections.defaultdict(list))
stage_order = []
cur = None
cur_stage = None
for line in open(sys.argv[1]):
    line = line.rstrip()
    m = BLOCK.match(line)
    if m:
        _, ub, pp, cur_stage = m.groups()
        cur = (int(ub), int(pp))
        if cur_stage not in stage_order:
            stage_order.append(cur_stage)
        continue
    r = ROW.match(line)
    if r and cur is not None:
        _, pp_tps, _, tg_tps = r.groups()
        pp_runs[cur][cur_stage].append(float(pp_tps))
        tg_runs[cur][cur_stage].append(float(tg_tps))

print("stages: %s" % " -> ".join(stage_order))
print("%-7s %-7s %-34s %s" % ("ubatch", "prompt", "mean pp tok/s per stage", "step deltas / cumulative"))
for (ub, pp) in sorted(pp_runs):
    means = [statistics.mean(pp_runs[(ub, pp)][s]) for s in stage_order]
    steps = ["%s->%s %+.2f%%" % (stage_order[i - 1], stage_order[i],
                                 100 * (means[i] - means[i - 1]) / means[i - 1])
             for i in range(1, len(means))]
    cum = 100 * (means[-1] - means[0]) / means[0]
    tg0 = statistics.mean(tg_runs[(ub, pp)][stage_order[0]])
    tgn = statistics.mean(tg_runs[(ub, pp)][stage_order[-1]])
    print("ub%-6d pp%-6d %-34s %s  | cumulative %+.2f%% | tg %+.2f%%" %
          (ub, pp, " / ".join("%.1f" % m for m in means), "; ".join(steps),
           cum, 100 * (tgn - tg0) / tg0))
print()
print("%-7s %-7s %-14s %s" % ("ubatch", "prompt", "tg8 tok/s", "min-max per stage"))
for (ub, pp) in sorted(tg_runs):
    tgs = ["%.1f-%.1f" % (min(tg_runs[(ub, pp)][s]), max(tg_runs[(ub, pp)][s])) for s in stage_order]
    print("ub%-6d pp%-6d %-14s %s" % (ub, pp, "", " ".join(tgs)))
