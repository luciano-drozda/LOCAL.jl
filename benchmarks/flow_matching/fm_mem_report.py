"""fm_mem_report.py: tables of time and memory of fm_loss in STADE and JAX from the result of a harness job (S0full, plan Part step 0).
   python3 fm_mem_report.py RESULT.json [--jx JX2.json,JX3.json] [--out FILE.md]
Memory readings (PROCEDURE.md section 4, rules R2, R3, R5, R11):
  STADE exact, old   = live setup + bytes that one call allocates (config C, CUDA.@allocated). An upper bound.
  STADE exact, live  = live setup + live peak of the temporary arrays of one call (config K for the primal, config K for the adjoint of C). Control W must equal the cumulative sum.
  JAX peak           = peak_bytes_in_use of the memory phase (it holds compile scratch).
  JAX footprint      = live bytes before the first call + output bytes + temporary bytes of memory_analysis() (diag phase).
  JAX peak, autotune off = peak_bytes_in_use after 3 calls of the program compiled with XLA_FLAGS=--xla_gpu_autotune_level=0 (config Ja0).
Gap = STADE / JAX. Below 1: STADE uses less. The gap to the JAX footprint and to the JAX peak is quoted as a range (R3)."""
import json, math, sys

MB = 1e6
args = sys.argv[1:]
res = json.load(open(args[0]))
jx = [json.load(open(p)) for p in (args[args.index("--jx") + 1].split(",") if "--jx" in args else [])]
outp = args[args.index("--out") + 1] if "--out" in args else None
lines = []
P = lambda s="": lines.append(s)

stade = {}   # (config, phase, size) -> record
for r in res["runs"]:
    if r["fw"] == "stade" and isinstance(r.get("result"), dict):
        for x in r["result"].get("results", []):
            stade[(r["config"], r["phase"], x.get("size"))] = x
jax = {}
for r in res["runs"]:
    if r["fw"] == "jax" and isinstance(r.get("result"), dict):
        jax[(r["config"], r["phase"], r["size"])] = r["result"]
sizes = [s for s in dict.fromkeys(k[2] for k in stade if k[0] == "C" and k[1] == "mem_adjoint")]


def fp(size, prog):
    d = jax.get(("J", "diag_" + prog, size))
    if not d or "analysis" not in d:
        return None
    a = d["analysis"]
    before = d["mem_stage"]["inputs"]["bytes_in_use"] if "mem_stage" in d else None
    return None if before is None else (before + a["output_size_in_bytes"] + a["temp_size_in_bytes"]) / MB


def a0(size, prog):
    d = jax.get(("Ja0", "diag_" + prog, size))
    try:
        return d["mem_stage"]["after_3_calls"]["peak_bytes_in_use"] / MB
    except Exception:
        return None


def gap(a, b):
    return None if (a is None or b is None or b == 0) else a / b


def f(x, nd=1):
    return "-" if x is None else (f"{x:.{nd}f}")


P("# fm_loss on a V100: time and memory, STADE against JAX (full protocols)\n")
P(f"Job {res.get('slurm_job')} on {res.get('host')}, {res.get('seconds')} s. STADE commit {res['versions'].get('stade_commit','')[:9]} (dirty {res['versions'].get('stade_dirty')}).\n")
# ---- control W and the plain configs
P("## Control of the live peak (rule R11)\n")
P("| size | cumulative MB (C) | live peak MB (L) | live peak MB (K) | control W MB | W equals cumulative |")
P("|---|---:|---:|---:|---:|---|")
ctrl_ok = True
for s in sizes:
    c = stade.get(("C", "mem_adjoint", s), {}); l = stade.get(("L", "mem_adjoint", s), {}); k = stade.get(("K", "mem_adjoint", s), {}); w = stade.get(("W", "mem_adjoint", s), {})
    cum = c.get("alloc_adjoint_call_mb"); wv = w.get("live_peak_adjoint_call_mb")
    ok = cum is not None and wv is not None and abs(cum - wv) < 0.01
    ctrl_ok &= ok
    P(f"| {s} | {f(cum,2)} | {f(l.get('live_peak_adjoint_call_mb'),2)} | {f(k.get('live_peak_adjoint_call_mb'),2)} | {f(wv,2)} | {'yes' if ok else 'NO'} |")
P(f"\nControl W: {'passes in every size' if ctrl_ok else 'FAILS: do not use the live peak'}.\n")
# ---- adjoint memory
P("## Memory of the adjoint (exact readings, MB)\n")
P("| size | STADE live setup | STADE exact, old | STADE exact, live | JAX peak | JAX footprint | JAX peak, autotune off | gap to peak | gap to footprint | range (live) |")
P("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for s in sizes:
    c = stade.get(("C", "mem_adjoint", s), {}); l = stade.get(("L", "mem_adjoint", s), {}); j = jax.get(("J", "mem_adjoint", s), {})
    old = c.get("peak_exact_adjoint_mb"); live = l.get("peak_live_adjoint_mb"); jp = j.get("peak_mb"); jf = fp(s, "adjoint"); j0 = a0(s, "adjoint")
    g1, g2 = gap(live, jp), gap(live, jf)
    rng = "-" if g1 is None or g2 is None else f"{min(g1,g2):.2f} to {max(g1,g2):.2f}"
    P(f"| {s} | {f(c.get('live_setup_mb'))} | {f(old)} | {f(live)} | {f(jp)} | {f(jf)} | {f(j0)} | {f(g1,2)} | {f(g2,2)} | {rng} |")
P("\nThe live setup of STADE holds the inputs, the gradient buffers and the scratch arrays that the kernel needs. The JAX function never reads feat, h1, h2, h3 (unread_names), so they are not on the JAX device (rule R1). JAX forms them as temporaries.\n")
# ---- primal memory
P("## Memory of the primal (exact readings, MB)\n")
P("| size | STADE exact, old | STADE exact, live | JAX peak | JAX footprint | JAX peak, autotune off | gap to peak | gap to footprint |")
P("|---|---:|---:|---:|---:|---:|---:|---:|")
for s in sizes:
    c = stade.get(("C", "mem_primal", s), {}); k = stade.get(("K", "mem_primal", s), {}); j = jax.get(("J", "mem_primal", s), {})
    old = c.get("peak_exact_primal_mb"); live = k.get("peak_live_primal_mb", old); jp = j.get("peak_mb"); jf = fp(s, "primal"); j0 = a0(s, "primal")
    P(f"| {s} | {f(old)} | {f(live)} | {f(jp)} | {f(jf)} | {f(j0)} | {f(gap(live,jp),2)} | {f(gap(live,jf),2)} |")
# ---- driver readings
P("\n## Driver readings (MB above the baseline, nvidia-smi for JAX)\n")
P("| size | STADE adjoint | JAX adjoint | gap | STADE primal | JAX primal | gap |")
P("|---|---:|---:|---:|---:|---:|---:|")
for s in sizes:
    ca = stade.get(("C", "mem_adjoint", s), {}); cp = stade.get(("C", "mem_primal", s), {}); ja = jax.get(("J", "mem_adjoint", s), {}); jp = jax.get(("J", "mem_primal", s), {})
    da, dp = ca.get("mem_peak_adjoint_mb"), cp.get("mem_peak_primal_mb"); xa, xp = ja.get("mem_peak_adjoint_mb"), jp.get("mem_peak_primal_mb")
    big = lambda a, b: gap(a, b) if (a and b and a >= 34 and b >= 34) else None
    P(f"| {s} | {f(da,0)} | {f(xa,0)} | {f(big(da,xa),2)} | {f(dp,0)} | {f(xp,0)} | {f(big(dp,xp),2)} |")
P("\nA gap is computed only when both readings are 34 MB or more (the allocators round up, PROCEDURE 4.5).\n")
# ---- time
P("## Time (ms, host clock with device synchronization)\n")
P("| size | STADE primal | JAX primal (harness) | STADE adjoint | JAX adjoint (harness) | gap adjoint (harness) | STADE adjoint, earlier job | JAX grad, loss only, earlier job | gap adjoint (loss only) | change of STADE adjoint |")
P("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
earlier = {}
for d in jx:
    for c in d["cases"]:
        earlier[f"b{c['nb']}_h{c['n_h']}"] = (c["adjoint"]["median_ms"], c["jax_grad_all"]["median_ms"], d.get("stade_version"))


def tm(cfg, phase, size, key):
    x = stade.get((cfg, phase, size), {})
    return x.get(key)


def jt(phase, size):
    d = jax.get(("J", phase, size))
    try:
        return d["time"]["median"] * 1000
    except Exception:
        return None


for s in sizes:
    lab = s.replace("bench_", "")
    sp = None; sa = None
    for r in res["runs"]:
        if r["fw"] == "stade" and r["config"] == "C" and r["phase"] == "time" and isinstance(r.get("result"), dict):
            for x in r["result"].get("results", []):
                if x.get("size") == s:
                    sp = 1000 * (x.get("primal_wall") or x.get("primal") or {}).get("median", float("nan")); sa = 1000 * (x.get("adjoint_wall") or x.get("adjoint") or {}).get("median", float("nan"))
    jp = ja = None
    jd = jax.get(("J", "time", s))
    try:
        jp = jd["primal"]["median"] * 1000; ja = jd["adjoint"]["median"] * 1000
    except Exception:
        jp = ja = None
    e = earlier.get(lab)
    P(f"| {lab} | {f(sp,3)} | {f(jp,3)} | {f(sa,3)} | {f(ja,3)} | {f(gap(sa,ja),2)} | {f(e[0],3) if e else '-'} | {f(e[1],3) if e else '-'} | {f(gap(sa,e[1]),2) if e else '-'} | {('%+.1f %%' % (100*(sa/e[0]-1))) if (e and sa) else '-'} |")
P("\nThe harness JAX function returns feat, h1, h2, h3 (the scratch arrays of the STADE kernel) and the loss. The earlier job (JX2, JX3, JX4) differentiates the loss only. The harness JAX gradient is therefore slower. Use the loss-only column for the gap of the adjoint.\n")
txt = "\n".join(lines)
if outp:
    open(outp, "w").write(txt + "\n")
print(txt)
