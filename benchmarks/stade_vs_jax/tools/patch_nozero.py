"""Builds the timing experiment of job ZFILL1: a copy of a generated STADE runner script whose adjoint does not zero the cotangent of an output buffer.
Usage: python3 patch_nozero.py [--partial] IN.jl OUT.jl ARRAY [ARRAY ...]
ARRAY is the name of an array that the primal kernel only writes (for example un). The adjoint zeroes the cotangent of an array that it overwrites
(`unb[idx] = 0.0`). The script removes the launch of every kernel of the adjoint whose only work is that zeroing, for the arrays that you name.
In a kernel that does other work too (the zeroing is fused with the recomputed primal), it deletes only the lines `ARRAYb[...] = 0.0` of the named arrays.
A kernel that only zeroes another array is not removed. The script stops if the zeroing that it removes does not cover exactly the arrays
that you named, or if it finds none. With --partial it stops only if it finds none; it prints the names without a zeroing.
After the call, the cotangent of an output buffer keeps its seed. The gradient of every other array does not change, if the named arrays are never
read by the primal kernel (the JAX diag results list them in `unread_names`). The check of the job is `grad_relerr_by` of the time phase: it must be
small for every array except the named cotangents.
The edit is a patch of the generated text. It is not a STADE feature. It shows what the zeroing costs."""
import re, sys

partial = "--partial" in sys.argv
sys.argv = [a for a in sys.argv if a != "--partial"]
if len(sys.argv) < 4:
    sys.exit(__doc__)
src = open(sys.argv[1]).read()
want = {a + "b" for a in sys.argv[3:]}
name = re.search(r'const NAME = "([^"]+)"', src).group(1)
launcher = re.search(r"^function %s_b_cuda\(.*?^end\n" % re.escape(name), src, re.S | re.M)
if not launcher:
    sys.exit("no launcher %s_b_cuda in the script" % name)
removed, zeroed, edited = [], set(), {}
for m in re.finditer(r"^function (cuda_kernel_%s_b_\d+!)\(.*?^end\n" % re.escape(name), src, re.S | re.M):
    kname, body = m.group(1), m.group(0)
    lines = [l.strip() for l in body.splitlines()[1:-1]]
    # every statement that changes an array element: plain store, compound store, or atomic add (`CUDA.@atomic x[k] += v`)
    assigns = [l for l in lines if re.match(r"(CUDA\.@atomic\s+)?\w+\[.*\]\s*[-+*/]?= ", l)]
    other = [l for l in assigns if not re.match(r"\w+\[[^\]]*\] = 0\.0$", l)]
    arrs = {l.split("[")[0] for l in assigns}
    if assigns and not other and arrs <= want:
        removed.append(kname); zeroed |= arrs        # the whole kernel is the zeroing
    elif other:
        pat = re.compile(r"^[ \t]*(%s)\[[^\]\n]*\] = 0\.0\n" % "|".join(sorted(want)), re.M)
        hits = pat.findall(body)
        if hits:
            edited[m.group(0)] = pat.sub("", body); zeroed |= set(hits)
if not removed and not edited:
    sys.exit("no kernel of %s zeroes %s" % (name, sorted(want)))
if zeroed != want and not partial:
    sys.exit("the zeroing found (%s %s) covers %s, you named %s" % (removed, [k[:60] for k in edited], sorted(zeroed), sorted(want)))
new = launcher.group(0)
for k in removed:
    new, n = re.subn(r"^[ \t]*@cuda [^\n]*\b%s\([^\n]*\n" % re.escape(k), "", new, flags=re.M)
    assert n == 1, "launch of %s not found exactly once" % k
out = src.replace(launcher.group(0), new)
for old_body, new_body in edited.items():
    assert out.count(old_body) == 1
    out = out.replace(old_body, new_body)
open(sys.argv[2], "w").write(out)
print("no zeroing found for:", ", ".join(sorted(want - zeroed)) or "-", "| ", end="")
print("removed the launch of", ", ".join(removed) or "no kernel", "| deleted the zero stores in", len(edited), "kernel(s) | zeroed:", ", ".join(sorted(zeroed)))
