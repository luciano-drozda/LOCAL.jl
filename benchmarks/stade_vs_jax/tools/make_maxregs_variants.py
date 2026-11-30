"""Makes variants of a generated STADE script with a register cap on the tiled contraction kernels (hand test, no change to STADE).
Usage: python3 make_maxregs_variants.py SCRIPT OUTDIR NAME CAP [CAP ...]
Writes OUTDIR/all/NAME_A.jl (a copy) and OUTDIR/all/NAME_R<CAP>.jl. In the copy, every launch "@cuda threads = (16, 16) blocks" becomes
"@cuda maxregs = CAP threads = (16, 16) blocks". The thread block (16, 16) is the one of the contraction kernels (variables __ct_*).
The result of the kernels does not change, only the compiler limit on the registers for each thread."""
import os, sys
src, out, name = sys.argv[1:4]
caps = sys.argv[4:]
s = open(src).read()
os.makedirs(os.path.join(out, "all"), exist_ok=True)
open(os.path.join(out, "all", f"{name}_A.jl"), "w").write(s)
pat = "@cuda threads = (16, 16) blocks"
n = s.count(pat)
if n == 0:
    sys.exit("no contraction launch found")
for c in caps:
    open(os.path.join(out, "all", f"{name}_R{c}.jl"), "w").write(s.replace(pat, f"@cuda maxregs = {c} threads = (16, 16) blocks"))
    print(f"R{c}: {n} launches changed")
