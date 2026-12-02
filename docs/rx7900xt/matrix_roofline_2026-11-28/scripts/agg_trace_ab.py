#!/usr/bin/env python3
"""Regenerate the NOTES.md section 3 / section 10.1 kernel tables from rocprofv3 kernel traces.

Give it the base trace and the patched trace for one --ubatch setting; it prints the
per-kernel table (ms, share, dispatches, us/token for an 8192-token prefill) for both
binaries plus the base->patched delta, and the WMMA-class share used in the prose.

    scripts/agg_trace_ab.py tr_base_ub512/t_kernel_trace.csv tr_patched_ub512/t_kernel_trace.csv
"""
import collections
import csv
import sys

TOK = float(sys.argv[3]) if len(sys.argv) > 3 else 8192.0


def load(path):
    tot, cnt = collections.defaultdict(float), collections.defaultdict(int)
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                d = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
            except (ValueError, KeyError):
                continue
            n = row["Kernel_Name"].split("<")[0].replace("(anonymous namespace)::", "")
            n = n.replace("void ", "").strip()[:44]
            tot[n] += d
            cnt[n] += 1
    return tot, cnt


base, bcnt = load(sys.argv[1])
patched, pcnt = load(sys.argv[2])
gb, gp = sum(base.values()), sum(patched.values())


def wmma_share(tot):
    return sum(d for n, d in tot.items() if "wmma" in n.lower()) / sum(tot.values()) * 100


print("%-44s%9s%6s%7s%9s%9s%6s%7s%9s%8s" %
      ("kernel", "base ms", "%", "disp", "b us/tok", "patch ms", "%", "disp", "p us/tok", "delta"))
for n in sorted(set(base) | set(patched), key=lambda k: -base.get(k, 0.0))[:22]:
    b, p = base.get(n, 0.0), patched.get(n, 0.0)
    if max(b, p) / gb * 100 < 0.4:
        continue
    delta = (p - b) / b * 100 if b else float("nan")
    print("%-44s%9.2f%6.1f%7d%9.2f%9.2f%6.1f%7d%9.2f%7.1f%%" %
          (n, b / 1e6, 100 * b / gb, bcnt.get(n, 0), b / 1e3 / TOK,
           p / 1e6, 100 * p / gp, pcnt.get(n, 0), p / 1e3 / TOK, delta))
print("%-44s%9.2f%6.1f%7d%26.2f%9.2f%15.1f%%" %
      ("TOTAL GPU kernel time", gb / 1e6, 100.0, sum(bcnt.values()), 0.0, gp / 1e6,
       100 * (gp - gb) / gb))
print("dispatches: base %d patched %d | WMMA-class share: base %.1f%% patched %.1f%%" %
      (sum(bcnt.values()), sum(pcnt.values()), wmma_share(base), wmma_share(patched)))
for grp in ("moe_gate_up_wmma_kernel", "moe_down_wmma_kernel"):
    keys = [k for k in set(base) | set(patched) if grp in k]
    b = sum(base.get(k, 0.0) for k in keys)
    p = sum(patched.get(k, 0.0) for k in keys)
    print("%s: %.1f -> %.1f ms (%.1f%% of prefill -> %.1f%%), %+.1f%%" %
          (grp, b / 1e6, p / 1e6, 100 * b / gb, 100 * p / gp, 100 * (p - b) / b))
