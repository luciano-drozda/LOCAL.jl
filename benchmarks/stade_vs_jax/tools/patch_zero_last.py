"""Moves the store of the zero of a consumed adjoint to the end of each generated CUDA kernel.
Usage: python3 patch_zero_last.py IN.jl OUT.jl
The generated reverse kernels read an adjoint `x[p]` and store 0 to it at once (`__oldb_0 = x[p]`, then `x[p] = 0.0f0`), and update other arrays after that.
In the isolated kernels of results/mg2d_level1_2026-12-07 the kernel is 2.1 to 2.4 times faster when this store comes last.
The edit is a patch of the generated text. It is not a STADE feature. It shows what the order of the store costs in the solver.
A store is moved only when all of these hold:
  1. It is a statement `NAME[INDEX] = 0.0f0` (or `0.0`) at the top level of the kernel body, not inside an `if` or a `for`.
  2. After it, the body has other statements before the final `return nothing` (a store that is already last stays).
  3. No later statement mentions NAME (a read, a write, or an argument of a helper). Then no later statement of the thread can see the difference.
  4. No variable of INDEX is assigned by a later statement (the address would change).
  5. No later statement returns (a return would skip the store).
The script prints how many stores it moved and how many it left, for each reason."""
import collections, re, sys

ZERO = re.compile(r"^(\s*)(\w+)\[(.+)\] = 0\.0(?:f0)?$")
IDENT = re.compile(r"[A-Za-z_]\w*")

def patch_kernel(text, stats, off=()):
    L = text.split("\n")
    fin = max(i for i, l in enumerate(L) if l.strip() == "return nothing")
    base = len(L[fin]) - len(L[fin].lstrip())
    moved = []
    cand = [i for i, l in enumerate(L[:fin]) if (m := ZERO.match(l)) and len(m.group(1)) == base]
    for s in cand:
        m = ZERO.match(L[s]); name, index = m.group(2), m.group(3)
        later = [L[j] for j in range(s + 1, fin) if j not in moved]
        if not [l for l in later if l.strip()]:
            stats["already last"] += 1; continue
        if "array" not in off and any(re.search(r"\b%s\b" % re.escape(name), l) for l in later):
            stats["array used later"] += 1; continue
        vars_ = {v for v in IDENT.findall(index)}
        if "index" not in off and any(re.match(r"^\s*(%s)\s*[-+*/]?=\s" % "|".join(map(re.escape, vars_)), l) for l in later if vars_):
            stats["index variable assigned later"] += 1; continue
        if "return" not in off and any(re.search(r"\breturn\b", l) for l in later):
            stats["return after the store"] += 1; continue
        moved.append(s); stats["moved"] += 1
    if not moved:
        return text
    stores = [L[s] for s in moved]
    keep = [l for j, l in enumerate(L) if j not in set(moved)]
    fin2 = max(i for i, l in enumerate(keep) if l.strip() == "return nothing")
    keep[fin2:fin2] = stores
    return "\n".join(keep)

def main(inp, out, off=()):
    src = open(inp).read(); stats = collections.Counter(); n_kernels = 0
    def sub(m):
        nonlocal n_kernels
        new = patch_kernel(m.group(0), stats, off)
        n_kernels += new != m.group(0)
        return new
    res = re.sub(r"^function cuda_kernel_\w+!\(.*?^end\n", sub, src, flags=re.S | re.M)
    if not stats["moved"]:
        sys.exit("no store was moved: " + str(dict(stats)))
    open(out, "w").write(res)
    print("kernels changed: %d; stores: %s" % (n_kernels, dict(stats)))

if __name__ == "__main__":
    # --disable array|index|return switches one guard off. Only the sabotage tests use it.
    a = [x for x in sys.argv[1:] if not x.startswith("--disable=")]
    off = tuple(x.split("=")[1] for x in sys.argv[1:] if x.startswith("--disable="))
    if len(a) != 2: sys.exit(__doc__)
    main(a[0], a[1], off)
