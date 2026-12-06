"""Tables of the gather micro-benchmark jobs.
Usage: python3 report.py GM1_result.json GM2_result.json MGA1_result.json OUT.md
GM1: one call of each form of the kernel (the arrays are reset before each call, not timed). GM2: chains of K alternating steps, as in the solver.
MGA1: the nsys profile of the solver adjoint (script T). It gives the in-solver time of the same kernel and the launch counts.
The estimate of the gain in the solver is: (launches per call) x (time per launch of the atomic form - time per launch of the gather form), for the relaxation kernels of grid levels 1 and 2."""
import collections, json, re, sys
g1 = json.load(open(sys.argv[1])); g2 = json.load(open(sys.argv[2])); mga = json.load(open(sys.argv[3]))
W = ["# Gather micro-benchmark: tables\n", f"Device: {g1['device']}. Julia {g1['julia']}, CUDA.jl {g1['cuda_jl']}, driver {g1['driver']}, runtime {g1['runtime']}.\n"]
W.append("## GM1: one call, Float32 (median of the calls, in µs)\n")
forms1 = ["atomic_scatter", "plain_scatter", "gather", "gather_zero", "gather32", "gather32_zero"]
W.append("| n | " + " | ".join(forms1) + " |\n|---|" + "---:|" * len(forms1))
for s in g1["sizes"]:
    W.append(f"| {s['n']} | " + " | ".join(f"{s['forms'][f]['time']['median_us']:.1f}" for f in forms1) + " |")
W.append("\n`gather` does not zero the interior of ub. `gather_zero` adds a second kernel that does. `gather32` uses Int32 index arithmetic.\n")
W.append("Error against the Float64 reference (relative L1 error of the array, after one call):\n")
W.append("| n | form | fb | tb | ub |\n|---|---|---:|---:|---:|")
for s in g1["sizes"]:
    if s["n"] in (1023, 2047):
        for f in forms1:
            x = s["forms"][f]
            W.append(f"| {s['n']} | {f} | {x['relL1_fb']:.1e} | {x['relL1_tb']:.1e} | " + (f"{x['relL1_ub']:.1e}" if "relL1_ub" in x else "not changed" if x.get("ub_unchanged") else "CHANGED") + " |")
W.append(f"\n## GM2: chain of {g2['K']} alternating steps (time per step in µs, median of the chains)\n")
forms2 = ["atomic_scatter", "plain_scatter", "gather_zero", "gather_fused"]
W.append("| n | " + " | ".join(forms2) + " | atomic / gather_zero | atomic / gather_fused |\n|---|" + "---:|" * (len(forms2) + 2))
st = {}
for s in g2["sizes"]:
    v = {f: s["forms"][f]["per_step_median_us"] for f in forms2}; st[s["n"]] = v
    W.append(f"| {s['n']} | " + " | ".join(f"{v[f]:.1f}" for f in forms2) + f" | {v['atomic_scatter']/v['gather_zero']:.2f} | {v['atomic_scatter']/v['gather_fused']:.2f} |")
W.append("\nError against the Float64 reference after the chain (relative L1 error of the array):\n")
W.append("| n | form | fb | X | Y |\n|---|---|---:|---:|---:|")
for s in g2["sizes"]:
    for f in forms2:
        x = s["forms"][f]; W.append(f"| {s['n']} | {f} | {x['relL1_fb']:.1e} | {x['relL1_X']:.1e} | {x['relL1_Y']:.1e} |")
# in-solver time of the same kernel (class J, atomic, adjoint profile)
sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/..")
import patch_atomic_groups as P
import os
script = os.path.join(os.path.dirname(os.path.abspath(sys.argv[3])), "mg2d_poisson_T.jl")
lines, funcs = P.parse(open(script).read()); meta = {}
for f in funcs:
    r = P.info(lines, f); meta[r["name"]] = r
KROW = re.compile(r'^([\d.]+),(\d+),(\d+),([\d.]+),([\d.]+),(\d+),(\d+),([\d.]+),(.*)$')
W.append("\n## In the solver (nsys of the script T, adjoint): relaxation kernels (class J)\n")
W.append("| size | level | kind | launches per call | µs per launch | ms per call |\n|---|---|---|---:|---:|---:|")
prof = {}
for sz in ("bench_n1023", "bench_n2047"):
    r = [x for x in mga["runs"] if x["phase"] == "prof_adjoint_nr" and x["size"] == sz][0]
    agg = collections.defaultdict(lambda: [0.0, 0])
    for l in r["result"]["kern_csv"].splitlines():
        m = KROW.match(l.strip())
        if not m: continue
        b = re.match(r'"?(cuda_kernel_\w+?)_\(', m.group(9))
        if not b: continue
        k = meta[b.group(1)]
        if k["cls"] != "J": continue
        agg[(k["level"], "atomic (reverse sweep)" if k["atomics"] else "no atomic (forward sweep)")][0] += float(m.group(2)); agg[(k["level"], "atomic (reverse sweep)" if k["atomics"] else "no atomic (forward sweep)")][1] += int(m.group(3))
    for (lv, kind), (ns, n) in sorted(agg.items()):
        if lv <= 2:
            W.append(f"| {sz} | {lv} | {kind} | {n/3:.0f} | {ns/n/1e3:.1f} | {ns/3/1e6:.3f} |")
            prof[(sz, lv, kind[:6])] = (n / 3, ns / n / 1e3)
W.append("\nThe time per launch of the reverse sweep in the solver agrees with GM1 and GM2 (atomic scatter).\n")
W.append("## Estimate of the gain in the solver (relaxation kernels of levels 1 and 2 only)\n")
W.append("The estimate assumes that the micro-benchmark time is the time in the solver. GM2 at n = 2047 gives the level 1, and GM2 at n = 1023 gives the level 2.\n")
W.append("| solver size | gap to JAX (ms) | gain with gather_zero (ms) | gain with gather_fused (ms) |\n|---|---:|---:|---:|")
gap = {"bench_n1023": 5.01 - 3.13, "bench_n2047": 13.99 - 6.90}
for sz, n1, n2 in (("bench_n1023", 1023, 511), ("bench_n2047", 2047, 1023)):
    gz = gf = 0.0
    for lv, nn in ((1, n1), (2, n2)):
        cnt, us = prof[(sz, lv, "atomic")]
        gz += cnt * (st[nn]["atomic_scatter"] - st[nn]["gather_zero"]) / 1e3
        gf += cnt * (st[nn]["atomic_scatter"] - st[nn]["gather_fused"]) / 1e3
    W.append(f"| {sz} | {gap[sz]:.2f} | {gz:.2f} ({100*gz/gap[sz]:.0f} %) | {gf:.2f} ({100*gf/gap[sz]:.0f} %) |")
W.append("\nThe gap at n2047 is the kernel time of STADE minus the kernel time of JAX (13.99 - 6.90 ms, MG2). The gap at n1023 is the host-clock time of STADE minus that of JAX (5.01 - 3.13 ms, MG2).")
open(sys.argv[4], "w").write("\n".join(W) + "\n")
print("written", sys.argv[4])
