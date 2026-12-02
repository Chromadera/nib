#!/usr/bin/env python3
"""What the engine actually launched, straight from a rocprofv3 kernel trace.

`dsr_audit.py` reads the ISA of an object; this reads the *dispatch records* of a run, so it
answers the different question "which template instantiation ran, how many times, with how
many registers". That is the only way to see a launch-config change take effect in the engine
(a tier swap shows up as a different `<TM, WM, WN, GOUT>` on the same dispatch count), and the
VGPR column is what makes occupancy changes visible: RDNA3 has 2 SIMD32 units per CU with
1,536 VGPRs per SIMD32 (24-VGPR wave32 allocation granularity, max 16 waves/SIMD) and 64 KiB LDS
per CU, so for a 256-thread (8-wave) workgroup the blocks/CU ceiling is

    floor(2 * min(16, floor(1536 / alloc_vgpr)) / 8)   (also capped by LDS: 64 KiB / LDS_Block_Size)

Usage:  tier_audit.py <trace dir or csv> [...]        # one line per (kernel, tier, LDS, VGPR)
"""
import csv
import pathlib
import re
import sys
import collections

TIER = re.compile(r"::([a-z0-9_]*_wmma[a-z0-9_]*_kernel)<\s*([^>]*)>")


def blocks_per_cu(vgpr, lds, threads):
    if vgpr <= 0:
        return 0
    # RDNA3: 2 SIMD32s/CU, 1536 VGPRs/SIMD32, 24-VGPR wave32 granularity (capped at 256), max 16 waves/SIMD.
    alloc_vgpr = min(256, ((vgpr + 23) // 24) * 24)
    waves_per_cu = 2 * min(16, 1536 // alloc_vgpr)
    by_reg = waves_per_cu // max(threads // 32, 1)
    by_lds = (65536 // lds) if lds else 99
    return min(by_reg, by_lds)


def main(argv):
    for arg in argv:
        path = pathlib.Path(arg)
        csvp = path / "t_kernel_trace.csv" if path.is_dir() else path
        if not csvp.exists():
            print(f"!! missing {csvp}")
            continue
        rows = collections.Counter()
        for r in csv.DictReader(open(csvp)):
            name = r["Kernel_Name"]
            m = TIER.search(name)
            if not m:
                continue
            family, args = m.group(1), ",".join(a.strip() for a in m.group(2).split(",")[:4])
            lds, vgpr = int(r["LDS_Block_Size"]), int(r["VGPR_Count"])
            threads = int(r["Workgroup_Size_X"])
            grid = (int(r["Grid_Size_X"]), int(r["Grid_Size_Y"]))
            rows[(family, args, lds, vgpr, threads, grid)] += 1
        print(f"== {csvp.name} ({path.parent.name if path.is_file() else path.name})")
        for (family, args, lds, vgpr, threads, grid), n in sorted(rows.items(), key=lambda kv: -kv[1]):
            print(f"  {n:6d}  {family.replace('_kernel', ''):24s} <{args:>18s}>  "
                  f"LDS={lds:6d}  VGPR={vgpr:4d}  blk={threads:3d}  grid=({grid[0]},{grid[1]})  "
                  f"blocks/CU<={blocks_per_cu(vgpr, lds, threads)}")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
