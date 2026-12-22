"""Static scan of the temporary arrays that a generated STADE adjoint launcher allocates and frees (no GPU).
Usage: python3 alloc_scan.py SCRIPT.jl KERNEL NAME=VALUE [NAME=VALUE ...] [--elt-bytes 8]
SCRIPT is a generated runner script (all/KERNEL_A.jl). NAME=VALUE gives the integer arguments of the case (for example tt=1024 d=1024 nh=16 dff=4096).
The scan reads the function KERNEL_b_cuda. It finds each `X = CuArray{T}(undef, N)` and `X = CUDA.zeros(T, N)`, and each `CUDA.unsafe_free!(X)`.
It evaluates the scalar assignments of the launcher (for example `d3 = 3d`) to get the integer value of N. It walks the lines in order and prints:
  cumulative  the sum of all allocated bytes (what `CUDA.@allocated` reads for one call)
  peak live   the largest number of bytes that are allocated and not yet freed at one time (a free ends the life of an array)
The walk takes the launcher as straight-line code. An allocation inside a branch is counted as executed. The scan stops with a message if it
finds an allocation form that it does not know, so that no allocation is missed."""
import re, sys

args = sys.argv[1:]
eb = 8
events = "--events" in args
args = [a for a in args if a != "--events"]
if "--elt-bytes" in args:
    i = args.index("--elt-bytes"); eb = int(args[i + 1]); del args[i:i + 2]
path, kernel, sets = args[0], args[1], args[2:]
env = {k: int(v) for k, v in (s.split("=") for s in sets)}
src = open(path).read()
m = re.search(r"^function %s_b_cuda\(.*?^end\n" % re.escape(kernel), src, re.S | re.M)
if not m:
    sys.exit("no function %s_b_cuda in %s" % (kernel, path))
lines = m.group(0).splitlines()
ns = {"div": lambda a, b: int(a / b), "mod": lambda a, b: a % b, "Float64": float, "min": min, "max": max}


def jl(e):
    e = re.sub(r"(\d)([A-Za-z_])", r"\1*\2", e)          # Julia: 3d means 3*d
    return e


# scalar assignments of the launcher, at the first indentation level, evaluated until nothing new comes
assign = [(l.strip().split(" = ", 1)[0], l.strip().split(" = ", 1)[1]) for l in lines[1:]
          if re.match(r"^    [A-Za-z_]\w* = [^=]", l) and "CuArray" not in l and "CUDA" not in l and "[" not in l]
for _ in range(8):
    for name, ex in assign:
        if name in env:
            continue
        try:
            env[name] = int(eval(jl(ex), {**ns}, dict(env)))
        except Exception:
            pass
live, cum, peak, size, rows, ev = 0, 0, 0, {}, [], []
for n, l in enumerate(lines):
    s = l.strip()
    # a Float64 scalar adjoint is boxed in a one-element array: `scaleb = CuArray([scaleb])` (8 bytes, counted as one element; it is not freed)
    sc = re.match(r"^([\w!]+) = CuArray\(\[\w+\]\)$", s)
    if sc:
        size[sc.group(1)] = eb; live += eb; cum += eb; peak = max(peak, live)
        rows.append((n, sc.group(1), "[scalar]", eb)); ev.append(("a", sc.group(1), eb))
        continue
    if re.search(r"\b(CuArray|CUDA\.(zeros|ones|fill)|similar)\b", s) and not re.match(r"^[\w!]+ = (CuArray\{\w+\}\(undef, .*\)|CUDA\.zeros\(\w+, .*\))$", s):
        if "@cuda" not in s and "gemm" not in s and "view(" not in s:
            sys.exit("unknown allocation form at line %d: %s" % (n, s[:120]))
    a = re.match(r"^([\w!]+) = (?:CuArray\{\w+\}\(undef, (.*)\)|CUDA\.zeros\(\w+, (.*)\))$", s)
    if a:
        ex = a.group(2) or a.group(3)
        try:
            cnt = int(eval(jl(ex), {**ns}, dict(env)))
        except Exception as e:
            sys.exit("cannot evaluate the size `%s` at line %d (%s). Give the missing name with NAME=VALUE." % (ex, n, e))
        size[a.group(1)] = cnt * eb
        live += cnt * eb; cum += cnt * eb; peak = max(peak, live)
        rows.append((n, a.group(1), ex, cnt * eb)); ev.append(("a", a.group(1), cnt * eb))
        continue
    f = re.match(r"^CUDA\.unsafe_free!\(([\w!]+)\)$", s)
    if f:
        live -= size[f.group(1)]; ev.append(("f", f.group(1), size.pop(f.group(1))))
if events:                                   # one line per event: a BYTES (allocation) or f BYTES (free), then the two totals
    for k, _, b in ev:
        print(k, b)
    print("cumulative", cum, "peak", peak)
    sys.exit(0)
print("%-4s %-34s %-34s %10s" % ("line", "array", "size expression", "MB"))
for n, nm, ex, b in rows:
    print("%-4d %-34s %-34s %10.1f" % (n, nm, ex[:34], b / 1e6))
print("allocations: %d, never freed in the launcher: %d" % (len(rows), len(size)))
print("cumulative MB: %.1f" % (cum / 1e6))
print("peak live MB:  %.1f" % (peak / 1e6))
print("live at the end MB: %.1f" % (live / 1e6))
