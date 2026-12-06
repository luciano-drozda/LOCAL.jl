"""Makes a copy of STADE.jl that records, for every loop that the gather rewrite looks at, the line of `cgen_gather_loop` that refuses it.
Usage: python3 probe_gather_why.py SRC/STADE.jl OUT/STADE_probe.jl
The copy changes no result. Every `return nothing` of `cgen_gather_loop` stores its source line in `GATHER_WHY`, and `cgen_gather_expand` pushes
(loop variable, lo, hi, refusing line or 0, number of statements) to `GATHER_LOG`. Both are in module STADE. Run `probe_gather_why.jl` with the copy.
The line numbers are those of SRC/STADE.jl. A line of 0 means that the loop was rewritten."""
import sys
src = open(sys.argv[1]).read().split("\n")
a = next(i for i, l in enumerate(src) if l.startswith("function cgen_gather_loop("))
b = next(i for i, l in enumerate(src) if l.startswith("function cgen_gather_expand("))
n = 0
for i in range(a, b):
    if "return nothing" in src[i] and "NamedTuple" not in src[i]:
        src[i] = src[i].replace("return nothing", "return (GATHER_WHY[] = %d; nothing)" % (i + 1)); n += 1
anchor = "rep = cgen_gather_loop(stmt, tag[] + 1, ctx)"
for i in range(b, b + 8):
    if anchor in src[i]:
        src[i] = ("            GATHER_WHY[] = 0; " + anchor + "; push!(GATHER_LOG, (string(stmt.var), string(stmt.lo), string(stmt.hi), "
                  "rep === nothing ? GATHER_WHY[] : 0, length(stmt.body)))")
        break
else:
    sys.exit("anchor not found in cgen_gather_expand")
m = next(i for i, l in enumerate(src) if l.startswith("module STADE"))
src[m + 1:m + 1] = ["const GATHER_WHY = Ref(0)", "const GATHER_LOG = Any[]"]
open(sys.argv[2], "w").write("\n".join(src))
print(n, "returns instrumented")
