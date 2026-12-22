"""fm_ddp_report.py: tables of one DDP job of make_ddp_job.jl (Part A of ../PLAN_scaling_and_enzyme.md).
   python3 fm_ddp_report.py RESULT.json [--out FILE.md]
Weak scaling: the local batch stays the same, the global batch grows with the group. Efficiency = time of P1 / time of the group.
Strong scaling: the global batch stays the same. Speedup = time of P1 / time of the group. Efficiency = speedup / group size.
Noise: the spread of the rounds is (max - min) / median of the blocks. A spread above 5 % is marked."""
import json, statistics, sys

args = sys.argv[1:]
d = json.load(open(args[0]))
outp = args[args.index("--out") + 1] if "--out" in args else None
L = []
P = lambda s="": L.append(s)
f = lambda x, n=2: "-" if x is None else f"{x:.{n}f}"
size = lambda g: len(d["groups"][g])
gorder = sorted(d["groups"], key=lambda g: (size(g), g))

P(f"# DDP of the flow-matching step, {d['topology']}\n")
P(f"STADE {d['stade_version']}. Devices: {', '.join(sorted(set(d['devices'])))}. Hosts: {', '.join(d['hosts'])}. CUDA runtime {d['cuda_version']}, driver {d['driver_version']}. MPI is CUDA-aware: {d['mpi_has_cuda']}.\n")
P("Groups: " + ", ".join(f"{g} = ranks {d['groups'][g]}" for g in gorder) + ".\n")

# ---- check
P("## Gradient check (limit 1e-12, relative to the largest entry)\n")
P("| group | width | local batch | largest relative error | loss error | passes |")
P("|---|---:|---:|---:|---:|---|")
ok_all = True
for blk in d.get("check", []):
    r = blk[0]
    if "rel_err" not in r:
        continue
    ge = max(v for k, v in r["rel_err"].items() if k != "loss")
    ok = ge < 1e-12 and r.get("nonzero", False)
    ok_all &= ok
    P(f"| {r['group']} | {r['n_h']} | {r['nb_local']} | {ge:.2e} | {r['rel_err']['loss']:.2e} | {'yes' if ok else 'NO'} |")
P(f"\nAll checks pass: {'yes' if ok_all else 'NO'}.\n")

# ---- memory
mem = [r for blk in d.get("mem", []) for r in blk if "peak_exact_mb" in r]
if mem:
    P("## Memory of rank 0 (exact readings in MB)\n")
    P("| mode | group | width | local batch | live setup | exact peak (old: setup + one step) | bytes of one step | M1 growth | M2: live after 10 steps | live after leak steps | M2 equal | driver after |")
    P("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for r in mem:
        if r.get("rank") != 0:
            continue
        m2 = abs(r["live_10_mb"] - r["live_leak_mb"]) < 1.0
        P(f"| {r['mode']} | {r['group']} | {r['n_h']} | {r['nb']} | {f(r['setup_live_mb'],1)} | {f(r['setup_live_mb']+r['alloc_step_mb'],1)} | {f(r['alloc_step_mb'],1)} | {f(r['m1_live_growth_mb'],1)} | {f(r['live_10_mb'],2)} | {f(r['live_leak_mb'],2)} | {'yes' if m2 else 'NO'} | {f(r['after_driver_mb'],0)} |")
    P("\nThe exact peak is the live setup plus the bytes that one step allocates (the old reading of PROCEDURE.md section 4). The field `peak_exact_mb` of jobs before v0.10.22 added the live bytes before a settle, so it is too high. The report does not use it. The strong case of P4 has the local batch of the weak case (8192). The weak P4 row gives its memory.")
    P("\nM3 (weak scaling): the exact peak of a rank must not grow with the group. The rows of the weak mode show it. M1: the live growth is 100 MB. M2: the live bytes after the short run and after the long run are equal.\n")
    # M3
    P("| width | exact peak P1 | largest exact peak of a larger group | growth |")
    P("|---:|---:|---:|---:|")
    for w in sorted({r["n_h"] for r in mem}):
        rows = [r for r in mem if r["mode"] == "weak" and r["n_h"] == w and r.get("rank") == 0]
        p1 = [r for r in rows if r["group"] == "P1"]
        oth = [r for r in rows if r["group"] != "P1"]
        if p1 and oth:
            pk = lambda r: r["setup_live_mb"] + r["alloc_step_mb"]
            a = pk(p1[0]); b = max(pk(r) for r in oth)
            P(f"| {w} | {f(a,1)} | {f(b,1)} | {f(100*(b/a-1),1)} % |")
    P()

# ---- time
tm = d.get("time", [])
if tm:
    P("## Time per step (ms, median of the rotating blocks of rank 0, host clock with device synchronization)\n")
    for mode, label in (("weak", "Weak scaling (local batch fixed)"), ("strong", "Strong scaling (global batch fixed)")):
        P(f"### {label}\n")
        P("| width | " + " | ".join(f"{g} ms" for g in gorder) + " | spread (largest) | " + " | ".join(f"{g} {'efficiency' if mode=='weak' else 'speedup'}" for g in gorder if g != "P1") + (" | " + " | ".join(f"{g} efficiency" for g in gorder if g != "P1") if mode == "strong" else "") + " |")
        P("|---|" + "---:|" * (len(gorder) + 1 + (len(gorder) - 1) * (2 if mode == "strong" else 1)))
        for blk in tm:
            r0 = [r for r in blk if r["rank"] == 0][0]
            if r0["mode"] != mode:
                continue
            med = {g: statistics.median(r0["blocks_ms_per_step"][g]) for g in gorder if g in r0["blocks_ms_per_step"]}
            spr = {g: (max(v) - min(v)) / statistics.median(v) for g, v in r0["blocks_ms_per_step"].items()}
            sp = max(spr.values())
            row = f"| {r0['n_h']} | " + " | ".join(f(med.get(g), 3) for g in gorder) + f" | {100*sp:.1f} %{' (above 5 %)' if sp > 0.05 else ''} | "
            row += " | ".join(f(med["P1"] / med[g], 3) for g in gorder if g != "P1")
            if mode == "strong":
                row += " | " + " | ".join(f(med["P1"] / med[g] / size(g), 3) for g in gorder if g != "P1")
            P(row + " |")
        P()
    P("### Parts of one step, weak mode (ms)\n")
    P("| width | group | draw | reset | adjoint | allreduce | adam | allreduce share of the sum |")
    P("|---:|---|---:|---:|---:|---:|---:|---:|")
    for blk in tm:
        r0 = [r for r in blk if r["rank"] == 0][0]
        if r0["mode"] != "weak":
            continue
        for g in gorder:
            p = r0["parts"].get(g)
            if not p:
                continue
            tot = sum(p[k] for k in ("draw_ms", "reset_ms", "adjoint_ms", "allreduce_ms", "adam_ms"))
            P(f"| {r0['n_h']} | {g} | {f(p['draw_ms'],3)} | {f(p['reset_ms'],3)} | {f(p['adjoint_ms'],3)} | {f(p['allreduce_ms'],3)} | {f(p['adam_ms'],3)} | {100*p['allreduce_ms']/tot:.1f} % |")
    P()
    P("### Order bias\n")
    P("Each group runs in each position of the round in turn. The table gives the median time of the group by position of the round (ms, weak mode). A trend by position means that the clocks or the neighbours of the job change the result.\n")
    P("| width | group | " + " | ".join(f"pos {i+1}" for i in range(len(gorder))) + " |")
    P("|---:|---|" + "---:|" * len(gorder))
    for blk in tm:
        r0 = [r for r in blk if r["rank"] == 0][0]
        if r0["mode"] != "weak":
            continue
        for g in gorder:
            ts = r0["blocks_ms_per_step"].get(g); ps = r0["positions"].get(g)
            if not ts:
                continue
            cells = []
            for i in range(len(gorder)):
                v = [t for t, p in zip(ts, ps) if p == i + 1]
                cells.append(f(statistics.median(v), 3) if v else "-")
            P(f"| {r0['n_h']} | {g} | " + " | ".join(cells) + " |")
    P()
txt = "\n".join(L)
if outp:
    open(outp, "w").write(txt + "\n")
print(txt)
