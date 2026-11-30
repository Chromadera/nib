import sys, csv, collections
path = sys.argv[1]
tok = float(sys.argv[2]) if len(sys.argv) > 2 else 8192.0
tot = collections.defaultdict(float); cnt = collections.defaultdict(int)
grand = 0.0
with open(path) as f:
    for row in csv.DictReader(f):
        try:
            d = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
        except (ValueError, KeyError):
            continue
        n = row["Kernel_Name"].split("<")[0].replace("(anonymous namespace)::", "").strip()
        tot[n] += d; cnt[n] += 1; grand += d
print("%s: total GPU kernel time %.2f ms, %d dispatches" % (path, grand/1e6, sum(cnt.values())))
print("%-52s%10s%7s%8s%10s%9s" % ("kernel","ms","%","disp","us/disp","us/tok"))
for n, d in sorted(tot.items(), key=lambda x: -x[1])[:20]:
    print("%-52s%10.2f%7.1f%8d%10.1f%9.2f" % (n[:51], d/1e6, 100*d/grand, cnt[n], d/1e3/cnt[n], d/1e3/tok))
