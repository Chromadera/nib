#!/usr/bin/env python3
"""Static WMMA / LDS-fragment audit of Nib's HIP kernel objects.

For every kernel symbol in a gfx1100 code object this counts the WMMA instructions the
compiler emitted, the LDS fragment reads that feed them (`ds_read_*`/`ds_load_*`) and the
global loads that feed them, i.e. the `dsR/WMMA` ratio that NOTES.md section 2 shows to
predict RDNA3 WMMA throughput, together with the LDS tile footprint and register usage from
the AMDGPU metadata. It is an ISA-level measure over the whole kernel body (epilogues and
dequant math included), so read it as a relative shape indicator across kernels, not as the
per-inner-loop ratio. The `sbar` column counts `sched_barrier` lines in the ISA and is 0 for every
kernel on every tree: `__builtin_amdgcn_sched_barrier` is a MachineScheduler hint that never
survives to the ISA, so a barrier change is evidence at source level and in measured deltas only
(NOTES.md section 4, item 3).

    scripts/dsr_audit.py build                      # every .o in the build dir
    scripts/dsr_audit.py build/kernels_wmma.o build/kernels_moe_iq.o
    GPU_TARGET=gfx1100 scripts/dsr_audit.py build   # default
"""
import collections
import os
import re
import subprocess
import sys
import tempfile

ROCM = os.environ.get("ROCM_PATH", "/opt/rocm")
BIN = os.path.join(ROCM, "llvm", "bin")
TARGET = os.environ.get("GPU_TARGET", "gfx1100")

LDS_READ_RE = re.compile(r"\bds_(read|load)[a-z0-9_]*\b")
LDS_WRITE_RE = re.compile(r"\bds_(write|store)[a-z0-9_]*\b")
WMMA_RE = re.compile(r"\bv_wmma_[a-z0-9_]*\b")
GLOBAL_RE = re.compile(r"\bglobal_load_[a-z0-9_]*\b")
BARRIER_RE = re.compile(r"\bsched_barrier\b")
LABEL_RE = re.compile(r"^[0-9a-f]{8,16} <(.+)>:")


def objects(paths):
    objs = []
    for p in paths:
        if os.path.isdir(p):
            objs += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".o"))
        else:
            objs.append(p)
    return objs


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def unbundle(obj, work):
    fat, dev, host = (os.path.join(work, n) for n in ("fat.bin", "d.o", "h.o"))
    if sh([f"{BIN}/llvm-objcopy", "--dump-section", f".hip_fatbin={fat}", obj]).returncode != 0:
        return None
    if not os.path.exists(fat) or not os.path.getsize(fat):
        return None
    sh([f"{BIN}/clang-offload-bundler", "-type=o", "-unbundle", f"-input={fat}",
        f"-targets=host-x86_64-unknown-linux-gnu-,hip-amdgcn-amd-amdhsa--{TARGET}",
        f"-output={host}", f"-output={dev}"])
    return dev if os.path.exists(dev) and os.path.getsize(dev) else None


def metadata(dev):
    """kernel name -> dict of register / LDS sizes from the AMDGPU notes section."""
    notes = sh([f"{BIN}/llvm-readobj", "--notes", dev]).stdout
    out, name = {}, None
    for line in notes.splitlines():
        line = line.strip()
        if line.startswith(".name:"):
            name = line.split(":", 1)[1].strip()
        elif name and ":" in line:
            key, _, val = line.partition(":")
            key = key.strip().lstrip(".")
            if key in ("vgpr_count", "sgpr_count", "group_segment_fixed_size"):
                try:
                    out.setdefault(name, {})[key] = int(val)
                except ValueError:
                    pass
    return out


def demangle(names):
    if not names:
        return {}
    res = sh([f"{BIN}/llvm-cxxfilt"] if os.path.exists(f"{BIN}/llvm-cxxfilt") else ["c++filt"],
             input="\n".join(names))
    if res.returncode != 0:
        return {n: n for n in names}
    return dict(zip(names, res.stdout.split("\n")))


def short_name(mangled, demangled):
    """`moe_gate_up_wmma_kernel<MoeCfg<64,4,2,64,4,2,128>,Nvfp4Fmt>`-style label.

    Integer template args alone (`Li64E`) do not identify a MoE tier - the tile config arrives as a
    class template parameter - so the balanced `<...>` after the kernel id is taken from the
    demangled form. Without it two tiers of the same kernel collide in the table.
    """
    base = re.search(r"([A-Za-z0-9_]+_kernel)", demangled if "_kernel" in demangled else mangled)
    if not base:
        return demangled.split("(")[0][:60]
    start = demangled.find(base.group(1))
    args = ""
    if start >= 0:
        i = demangled.find("<", start)
        if i >= 0:
            depth, j = 0, i
            while j < len(demangled):
                if demangled[j] == "<":
                    depth += 1
                elif demangled[j] == ">":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            args = demangled[i:j + 1]
    args = re.sub(r"\s+", "", args).replace("inkling::", "").replace("(anonymousnamespace)::", "")
    return (base.group(1) + args)[:60]


def audit(obj):
    with tempfile.TemporaryDirectory() as work:
        dev = unbundle(obj, work)
        if dev is None:
            return None
        md = metadata(dev)
        counts = collections.OrderedDict()
        cur = None
        for line in sh([f"{BIN}/llvm-objdump", "-d", dev]).stdout.splitlines():
            m = LABEL_RE.match(line.strip())
            if m:
                cur = m.group(1)
                counts.setdefault(cur, collections.Counter())
                continue
            if cur is None:
                continue
            c = counts[cur]
            if LDS_READ_RE.search(line):
                c["lds_r"] += 1
            if LDS_WRITE_RE.search(line):
                c["lds_w"] += 1
            if GLOBAL_RE.search(line):
                c["gl"] += 1
            if WMMA_RE.search(line):
                c["wmma"] += 1
            if BARRIER_RE.search(line):
                c["sbar"] += 1
        rows = []
        for name, c in counts.items():
            if c["wmma"] == 0:
                continue
            meta = md.get(name, {})
            ratio = (c["lds_r"] + c["gl"]) / c["wmma"]
            rows.append((name, c["wmma"], c["lds_r"], c["gl"], ratio,
                         meta.get("group_segment_fixed_size", 0), meta.get("vgpr_count", 0),
                         c["sbar"]))
        return rows


def main():
    objs = objects(sys.argv[1:] or ["build"])
    print("target=%s objects=%d (WMMA-using kernels only)" % (TARGET, len(objs)))
    for obj in objs:
        rows = audit(obj)
        if not rows:
            continue
        dem = demangle([r[0] for r in rows])
        names = {k: short_name(k, v) for k, v in dem.items()}
        print("\n== %s: %d WMMA kernels" % (os.path.basename(obj), len(rows)))
        print("%-60s%6s%8s%7s%9s%8s%6s%6s" % ("kernel", "WMMA", "ds_r", "g_ld",
                                              "(ds+g)/W", "LDS B", "VGPR", "sbar"))
        for name, w, dr, gl, ratio, lds, vgpr, sbar in sorted(rows, key=lambda x: -x[1]):
            print("%-60s%6d%8d%7d%9.2f%8d%6d%6d" %
                  (names.get(name, name), w, dr, gl, ratio, lds, vgpr, sbar))


if __name__ == "__main__":
    main()
