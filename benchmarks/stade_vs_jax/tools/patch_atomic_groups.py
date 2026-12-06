"""Lists the device kernels of a generated STADE multigrid script that hold atomic adds, and builds timing-only variants in which the atomic adds
of chosen kernels are plain adds.
Usage:
  python3 patch_atomic_groups.py IN.jl --table                          print one line per kernel (name, level, class, atomics, own-index atomics)
  python3 patch_atomic_groups.py IN.jl OUT.jl [--classes J,E,X,P,S] [--levels 1,2] [--owned-only]
Kernel classes (from the text of the kernel body):
  J  Jacobi sweep, adjoint (the body has the factor 0.2)
  E  residual, adjoint (the body has 4.0 times 1/hh)
  X  restriction (full weighting), adjoint: 9 atomic adds into one array at the fine points around 2i, 2j
  P  prolongation, adjoint: the kernel has two grid offsets and calls `__stade_wa_runs!` (the atomic adds are inside the helper)
  S  start of the adjoint (norm of the residual, level 1)
  F  a kernel with no atomic add (forward sweep or other work; only in the report tool)
  ?  any other kernel with an atomic add
The level of a kernel is the grid number k of its range test (`n_k * n_k`).
Without --owned-only, every `CUDA.@atomic ` of a selected kernel is removed. The result of the adjoint is then WRONG (lost updates).
With --owned-only, only the atomic adds into an array whose adds in this kernel are ALL at the thread's own cell are removed. A cell that no other thread
of the kernel adds to needs no atomic add, so the result stays CORRECT (check it against the CPU).
The helper functions are never edited. A call of `__stade_wa_add!` or `__stade_wa_runs!` inside a selected kernel becomes a plain add (not with --owned-only)."""
import re, sys

def parse(src):
    lines = src.split("\n")
    funcs = []
    cur = None
    for i, l in enumerate(lines):
        m = re.match(r"\s*(?:@inline\s+)?function\s+(cuda_kernel_\w+?)!?\(([^)]*)\)", l)
        if m:
            cur = {"name": m.group(1), "args": m.group(2), "start": i, "end": None}
            funcs.append(cur)
        elif re.match(r"\s*(?:@inline\s+)?function\s+\w", l):
            cur = None
        elif cur is not None and re.match(r"end\s*$", l):
            cur["end"] = i
            cur = None
    return lines, funcs

def info(lines, f):
    body = lines[f["start"] + 1:f["end"]]
    txt = "\n".join(body)
    g = re.search(r"if __tid > (.*)", txt)
    lvl = int(re.findall(r"\bn(\d)\b", g.group(1))[0]) if g and re.findall(r"\bn(\d)\b", g.group(1)) else 0
    ats = [(m.group(1), m.group(2).strip(), start) for start, m in
           ((k, re.match(r"\s*CUDA\.@atomic (\w+)\[(.*)\] \+=", l)) for k, l in enumerate(body)) if m]
    # the thread's own cell: scalars assigned `X = oK + j * ldK + i + 1`
    own = set(re.findall(r"^\s*(\w+) = o\d \+ j \* ld\d \+ i \+ 1\s*$", txt, re.M))
    by_arr = {}
    for a, idx, k in ats:
        by_arr.setdefault(a, []).append(idx)
    helper_arrs = set(re.findall(r"__stade_wa_(?:add|runs)!\((\w+),", txt))
    # an array that a helper call also adds into is not owned: the tool cannot see where the helper call adds
    owned_arrs = {a for a, idxs in by_arr.items() if all(ix in own for ix in idxs) and a not in helper_arrs}
    n_own = sum(1 for a, idx, k in ats if a in owned_arrs)
    wa = len(re.findall(r"__stade_wa_add!\(", txt))
    runs = len(re.findall(r"__stade_wa_runs!\(", txt))
    offs = set(re.findall(r"\bo(\d)\b", f["args"]))
    if "nrm" in f["args"]: cls = "S"
    elif "0.2f0" in txt or "0.2 *" in txt or re.search(r"\b0\.2\b", txt): cls = "J"
    elif "hh" in f["args"] and "4.0f0" in txt: cls = "E"
    elif len(ats) == 9 and len(by_arr) == 1: cls = "X"
    elif runs >= 1 and len(offs) >= 2: cls = "P"
    elif not ats and not wa and not runs: cls = "F"
    else: cls = "?"
    return {"name": f["name"], "level": lvl, "cls": cls, "atomics": len(ats), "owned": n_own, "wa": wa, "runs": runs, "owned_arrs": owned_arrs,
            "arrs": sorted(by_arr), "start": f["start"], "end": f["end"]}

def main():
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    src = open(a[0]).read()
    lines, funcs = parse(src)
    rows = [info(lines, f) for f in funcs]
    rows = [r for r in rows if r["atomics"] or r["wa"] or r["runs"]]
    if "--table" in a:
        print("name\tlevel\tclass\tatomics\town_index_atomics\twa_add_calls\twa_runs_calls\tarrays")
        for r in rows:
            print(f"{r['name']}\t{r['level']}\t{r['cls']}\t{r['atomics']}\t{r['owned']}\t{r['wa']}\t{r['runs']}\t{','.join(r['arrs'])}")
        print(f"# {len(rows)} kernels, {sum(r['atomics'] for r in rows)} atomic adds, {sum(r['owned'] for r in rows)} at the own cell", file=sys.stderr)
        return
    out = a[1]
    def opt(name):
        return a[a.index(name) + 1] if name in a else None
    classes = set(opt("--classes").split(",")) if opt("--classes") else None
    levels = {int(x) for x in opt("--levels").split(",")} if opt("--levels") else None
    owned_only = "--owned-only" in a
    sel = [r for r in rows if (classes is None or r["cls"] in classes) and (levels is None or r["level"] in levels)]
    n = 0
    for r in sel:
        for k in range(r["start"] + 1, r["end"]):
            h = re.match(r"(\s*)__stade_wa_(?:add|runs)!\((\w+), ([^,]+), (.*)\)\s*$", lines[k])
            if h and not owned_only:
                # a helper call adds with atomic adds inside the helper: make it a plain add
                lines[k] = f"{h.group(1)}{h.group(2)}[{h.group(3)}] += {h.group(4)}"
                n += 1
                continue
            m = re.match(r"(\s*)CUDA\.@atomic (\w+)\[(.*)\] \+=(.*)$", lines[k])
            if not m: continue
            if owned_only and m.group(2) not in r["owned_arrs"]: continue
            lines[k] = f"{m.group(1)}{m.group(2)}[{m.group(3)}] +={m.group(4)}"
            n += 1
    assert n > 0, "no atomic add was replaced (check --classes and --levels)"
    open(out, "w").write("\n".join(lines))
    print(f"{n} atomic adds (including helper calls) replaced in {len(sel)} kernels")

if __name__ == "__main__":
    main()
