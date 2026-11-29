"""Memory comparison of STADE and JAX with the protocol of PROCEDURE.md section 4 (version of 2026-11-29).
Usage: python3 mem_report2.py --stade FILE [--stade FILE ...] --jax FILE [--jax FILE ...] --old FILE [--out FILE.md] [--f32-stade FILE]
  --stade   result of a STADE memory job (config C, phases mem_primal and mem_adjoint), float64. FULLM2_mem.json is one.
  --jax     result of a JAX job with the phases mem_primal, mem_adjoint, diag_primal and diag_adjoint (configs J, Ja0, and J32 and J32a0 for unet2).
  --old     the JAX results of the earlier memory job (FULLM2_mem.json). Its JAX memory phases held the unread output buffers on the device.
  --f32-stade  result of a STADE job in float32 (config S), for the unet2 float32 table.
Quantities of one JAX program (one row):
  peak, default   peak_bytes_in_use of the memory phase (autotuning on, unread arrays left off the device)
  footprint       resident footprint: the peak of the process before the first call (inputs and cotangents on the device) plus the output bytes and the
                  temporary bytes of the compiled program (memory_analysis()). It has no compile scratch. It counts the inputs that the program does not
                  need but that the user holds. (The arguments of memory_analysis() are not used: a linear program does not need its input.)
  peak, autotune off  peak_bytes_in_use after 3 calls with XLA_FLAGS=--xla_gpu_autotune_level=0 (the program may differ)
  driver          nvidia-smi reading above the baseline
  old peak        peak_bytes_in_use of the earlier job (unread output buffers on the device)
Gap = STADE exact / JAX reading. Below 1: STADE uses less."""
import json, math, sys
from collections import defaultdict

MB = 1e6


def args_of(flag):
    return [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == flag]


def load(p):
    return json.load(open(p))


def stade_rows(paths):
    out = {}
    for p in paths:
        for r in load(p)["runs"]:
            if r["fw"] != "stade" or not r.get("result"):
                continue
            for x in r["result"].get("results", []):
                out[(r["kernel"], r["config"], r["phase"], x["size"])] = x
    return out


def jax_rows(paths):
    out = {}
    for p in paths:
        for r in load(p)["runs"]:
            if r["fw"] != "jax" or not r.get("result") or r["result"].get("ok") is False:
                continue
            out[(r["kernel"], r["config"], r["size"], r["phase"])] = r["result"]
    return out


def gm(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else None


def med(v):
    v = sorted(x for x in v if x is not None)
    return None if not v else (v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2]))


def f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def r(a, b):
    return a / b if a and b else None


def build(st, jx, old, scfg, jc, prec):
    rows = []
    for (k, cfg, ph, sz), x in sorted(st.items()):
        if cfg != scfg or ph not in ("mem_primal", "mem_adjoint"):
            continue
        prog = "primal" if ph == "mem_primal" else "adjoint"
        ek, dk = (("peak_exact_primal_mb", "mem_peak_primal_mb") if prog == "primal" else ("peak_exact_adjoint_mb", "mem_peak_adjoint_mb"))
        m = jx.get((k, jc, sz, ph)); dg = jx.get((k, jc, sz, "diag_" + prog)); dg0 = jx.get((k, jc + "a0", sz, "diag_" + prog))
        o = old.get((k, "J", sz, ph)) if old and prec == "Float64" else None
        an = (dg or {}).get("analysis") or {}
        res0 = ((dg or {}).get("mem_stage") or {}).get("inputs", {}).get("peak_bytes_in_use")
        foot = (res0 + sum(an.get(q, 0) or 0 for q in ("output_size_in_bytes", "temp_size_in_bytes"))) / MB if an and "error" not in an and res0 is not None else None
        pk = lambda d: None if not d else (d["mem_stage"]["after_3_calls"]["peak_bytes_in_use"] or 0) / MB
        rows.append(dict(kernel=k, size=sz, prog=prog, stade=x.get(ek), stade_drv=x.get(dk), peak=(m or {}).get("peak_mb"), drv=(m or {}).get(dk),
                         foot=foot, peak_a0=pk(dg0), peak_diag=pk(dg), old=(o or {}).get("peak_mb"), unread=(m or {}).get("unread_mb")))
    return rows


def per_kernel(P, rows, title):
    P(f"\n### {title}\n")
    P("Geometric mean over the sizes of a kernel. Max = largest gap over the sizes. The old reading held unread buffers on the device.\n")
    P("| kernel | program | sizes | old gap | gap, peak | gap, footprint | max gap, peak | max gap, footprint |\n|---|---|---:|---:|---:|---:|---:|---:|")
    g = defaultdict(list)
    for x in rows:
        g[(x["kernel"], x["prog"])].append(x)
    for (k, prog), v in sorted(g.items()):
        h = lambda key: [r(x["stade"], x[key]) for x in v]
        mx = lambda key: max([a for a in h(key) if a] or [None]) if any(h(key)) else None
        P(f"| {k} | {prog} | {len(v)} | {f(gm(h('old')))} | {f(gm(h('peak')))} | {f(gm(h('foot')))} | {f(mx('peak'))} | {f(mx('foot'))} |")


def table(P, rows, title):
    P(f"\n### {title}\n")
    P("| kernel | size | program | STADE exact (MB) | JAX old peak | old gap | JAX peak | gap | JAX footprint | gap | JAX peak, autotune off | gap | unread bytes left off (MB) | STADE driver | JAX driver |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for x in rows:
        P(f"| {x['kernel']} | {x['size']} | {x['prog']} | {f(x['stade'], 1)} | {f(x['old'], 1)} | {f(r(x['stade'], x['old']))} | {f(x['peak'], 1)} | {f(r(x['stade'], x['peak']))} | "
          f"{f(x['foot'], 1)} | {f(r(x['stade'], x['foot']))} | {f(x['peak_a0'], 1)} | {f(r(x['stade'], x['peak_a0']))} | {f(x['unread'], 1)} | {f(x['stade_drv'], 1)} | {f(x['drv'], 1)} |")


def ltm(g):
    """cases where STADE uses less (gap below 0.995), ties (0.995 to 1.005) and more (above 1.005)"""
    return f"{sum(1 for v in g if v < 0.995)} / {sum(1 for v in g if 0.995 <= v <= 1.005)} / {sum(1 for v in g if v > 1.005)}"


def summary(P, rows, title):
    P(f"\n### {title}\n")
    P("Gap = STADE exact / JAX reading, over the cases that have both. Median and geometric mean over the cases. Last column: cases where STADE uses less (gap below 0.995), ties (0.995 to 1.005) and more (above 1.005).\n")
    P("| program | reading | cases | median gap | geometric mean | min | max | STADE less / tie / more |\n|---|---|---:|---:|---:|---:|---:|---:|")
    for prog in ("primal", "adjoint"):
        for name, key in (("old peak (unread buffers on the device)", "old"), ("peak, default autotuning", "peak"), ("resident footprint", "foot"), ("peak, autotune off", "peak_a0")):
            g = [r(x["stade"], x[key]) for x in rows if x["prog"] == prog]
            g = [v for v in g if v]
            if not g:
                continue
            P(f"| {prog} | {name} | {len(g)} | {f(med(g))} | {f(gm(g))} | {f(min(g))} | {f(max(g))} | {ltm(g)} |")
        g = [r(x["stade_drv"], x["drv"]) for x in rows if x["prog"] == prog and (x["stade_drv"] or 0) >= 34 and (x["drv"] or 0) >= 34]
        if g:
            P(f"| {prog} | driver reading (both at least 34 MB) | {len(g)} | {f(med(g))} | {f(gm(g))} | {f(min(g))} | {f(max(g))} | {ltm(g)} |")
    dev = [abs(x["peak_diag"] - x["peak"]) / x["peak"] for x in rows if x["peak"] and x["peak_diag"]]
    if dev:
        P(f"\nCross-check: the peak of the memory phase and the peak after 3 calls of the diag phase are two processes of the same program. Largest relative difference over {len(dev)} cases: {max(dev):.3f}. Cases above 0.05: {sum(1 for v in dev if v > 0.05)}.")


def main():
    st = stade_rows(args_of("--stade")); jx = jax_rows(args_of("--jax"))
    oldp = args_of("--old"); old = jax_rows(oldp) if oldp else {}
    out = (args_of("--out") or [None])[0]
    L = []; P = L.append
    P("# Memory of STADE and JAX, protocol of 2026-11-29 (tables)\n")
    P("Generated by `cluster/mem_report2.py`. STADE exact = live arrays plus the bytes that one call allocates. See the header of the script for the JAX readings.\n")
    rows64 = build(st, jx, old, "C", "J", "Float64")
    P("## 1. Float64, all kernels")
    summary(P, rows64, "Summary")
    per_kernel(P, rows64, "Each kernel")
    table(P, rows64, "Cases")
    f32 = args_of("--f32-stade")
    if f32:
        st32 = stade_rows(f32)
        rows32 = build(st32, jx, {}, "S", "J32", "Float32")
        P("\n## 2. Float32, unet2")
        summary(P, rows32, "Summary")
        table(P, rows32, "Cases")
    text = "\n".join(L) + "\n"
    if out:
        open(out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
