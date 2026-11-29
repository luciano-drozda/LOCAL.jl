"""Report of the unet2 Float32 comparison (plan: PLAN_unet2_float32.md).
Usage: python3 f32_report.py RESULT.json [RESULT.json ...] [--out FILE.md]
Reads the result files of jobs made by build_job.py. STADE configs: C and A (Float64), S and T (Float32). JAX configs: J (Float64) and J32 (Float32).
Prints (1) the checks of step 2: errors against the CPU, types, audit, changed elements and the JAX norms of both precisions,
(2) the gap in time (STADE time divided by JAX time, host clock of both) and (3) the gap in memory (exact and driver readings).
A gap below 1 means STADE is faster or smaller."""
import json, math, sys

PREC = {"C": "Float64", "A": "Float64", "S": "Float32", "T": "Float32", "J": "Float64", "J32": "Float32"}
JAXOF = {"C": "J", "A": "J", "S": "J32", "T": "J32"}


def load(p):
    return json.load(open(p))


def ms(st):
    return st["median"] * 1e3 if isinstance(st, dict) and "median" in st else None


def ratio(a, b):
    return a / b if a and b else None


def f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def e(x):
    return "-" if x is None else f"{x:.2e}"


def collect(paths):
    stade, jax, jobs, problems = {}, {}, [], []
    for p in paths:
        d = load(p)
        jobs.append({k: d.get(k) for k in ("host", "slurm_job", "seconds")})
        for r in d["runs"]:
            tag = f"{r['fw']} {r['config']} {r['kernel']} {r.get('size') or '-'} {r['phase']}"
            res = r.get("result")
            if r.get("status") or not res or r.get("exit") not in (0, "0"):
                problems.append(f"{tag}: status={r.get('status')!r} exit={r.get('exit')} stderr={str(r.get('stderr_tail'))[-300:]!r}")
            if not res:
                continue
            if r["fw"] == "stade":
                stade[(r["config"], r["phase"])] = {x["size"]: x for x in res.get("results", [])}
                stade[(r["config"], "versions")] = res.get("versions", {})
            else:
                if res.get("ok") is False:
                    problems.append(f"{tag}: {res.get('error')}")
                jax[(r["config"], r["size"], r["phase"])] = res
    return stade, jax, jobs, problems


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    if out and out in args:
        args.remove(out)
    stade, jax, jobs, problems = collect(args)
    L = []
    P = L.append
    P("# unet2 Float32: report\n")
    for j in jobs:
        P(f"Job {j['slurm_job']} on {j['host']}, {j['seconds']} s.")
    P("")
    if problems:
        P("## Problems\n")
        for x in problems:
            P(f"- {x}")
        P("")
    # ---------------- checks
    P("## 1. Checks\n")
    P("STADE: error against the CPU (Float64, same rounded inputs). The error is max |a - b| / max(|a|, |b|, 1) over the outputs (primal) and over the gradients.\n")
    P("| config | precision | size | primal error | gradient error | changed elements | nonzero gradient elements | audit Float64 words | audit Float64 literals | error text |\n|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for (cfg, ph), sizes in sorted(stade.items()):
        if ph != "time":
            continue
        for sz, x in sizes.items():
            P(f"| {cfg} | {x.get('precision', PREC.get(cfg, '?'))} | {sz} | {e(x.get('primal_relerr'))} | {e(x.get('grad_relerr'))} | {x.get('elements_changed', '-')} | "
              f"{x.get('grad_nonzero', '-')} | {x.get('audit_f64_words', '-')} | {x.get('audit_f64_literals', '-')} | {x.get('error', '')} |")
    P("\nJAX: norms of the outputs and of the gradients. The Float32 run and the Float64 run use the same inputs. The column is the largest relative difference of the norms.\n")
    P("| size | dtype Float32 (x64, matmul precision) | largest difference of output norms | largest difference of gradient norms | gradient norms finite |\n|---|---|---:|---:|---|")
    for (cfg, sz, ph), r in sorted(jax.items()):
        if cfg != "J32" or ph != "time":
            continue
        r0 = jax.get(("J", sz, ph))
        if not r0:
            continue
        do = max((abs(r["out_norm"][k] - r0["out_norm"][k]) / max(r0["out_norm"][k], 1e-300) for k in r0.get("out_norm", {}) if k in r.get("out_norm", {})), default=None)
        dg = max((abs(r["grad_norm"][k] - r0["grad_norm"][k]) / max(r0["grad_norm"][k], 1e-300) for k in r0.get("grad_norm", {}) if r0["grad_norm"][k] > 0 and k in r.get("grad_norm", {})), default=None)
        P(f"| {sz} | {r.get('dtype')} (x64 {r.get('x64')}, {r.get('matmul_precision')}) | {e(do)} | {e(dg)} | {r.get('grad_finite')} |")
    # ---------------- time
    P("\n## 2. Time (host clock of one call with a device synchronization, median, ms)\n")
    P("The gap is STADE time divided by JAX time of the same precision. Below 1: STADE is faster.\n")
    P("| size | STADE config | precision | STADE primal | JAX primal | gap primal | STADE adjoint | JAX adjoint | gap adjoint | gap primal (event timer) | gap adjoint (event timer) |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cfg in ("C", "A", "S", "T"):
        for sz, x in (stade.get((cfg, "time"), {}) or {}).items():
            j = jax.get((JAXOF[cfg], sz, "time"))
            if not j:
                continue
            sp, sa = ms(x.get("primal_wall")), ms(x.get("adjoint_wall"))
            jp, ja = ms(j.get("primal")), ms(j.get("adjoint"))
            P(f"| {sz} | {cfg} | {PREC[cfg]} | {f(sp)} | {f(jp)} | {f(ratio(sp, jp))} | {f(sa)} | {f(ja)} | {f(ratio(sa, ja))} | "
              f"{f(ratio(ms(x.get('primal')), jp))} | {f(ratio(ms(x.get('adjoint')), ja))} |")
    # ---------------- memory
    P("\n## 3. Memory (MB)\n")
    P("Exact: STADE arrays alive in the pool plus bytes one call allocates, JAX `peak_bytes_in_use`. Driver: device memory in use above the baseline. The gap is STADE divided by JAX. Below 1: STADE uses less.\n")
    P("| size | phase | STADE config | precision | STADE exact | JAX exact | gap exact | STADE driver | JAX driver | gap driver | STADE stacks |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for ph, ek, dk in (("mem_primal", "peak_exact_primal_mb", "mem_peak_primal_mb"), ("mem_adjoint", "peak_exact_adjoint_mb", "mem_peak_adjoint_mb")):
        for cfg in ("C", "A", "S", "T"):
            for sz, x in (stade.get((cfg, ph), {}) or {}).items():
                j = jax.get((JAXOF[cfg], sz, ph))
                if not j:
                    continue
                jn = j.get("peak_mb"); jd = j.get(dk if dk in j else dk)
                P(f"| {sz} | {ph[4:]} | {cfg} | {PREC[cfg]} | {f(x.get(ek), 1)} | {f(jn, 1)} | {f(ratio(x.get(ek), jn))} | {f(x.get(dk), 1)} | {f(jd, 1)} | "
                  f"{f(ratio(x.get(dk), jd))} | {f(x.get('stack_mb'), 1)} |")
    text = "\n".join(L) + "\n"
    if out:
        open(out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
