"""Tables for the question: why is JAX fast and large in float32 (unet2)? Input: the result file of a job made with the diag_* and prof_* phases.
Usage: python3 jax_f32_causes.py RESULT.json [--layers results/plan_2026-11-28/UNET2_LAYERS.md] [--out FILE.md]
Prints (1) the convolution algorithms of the compiled programs, (2) the memory of the device at four stages, (3) time with and without autotuning,
(4) the convolution kernels of the primal for each layer (JAX float64, JAX float32, STADE float32) with the nominal TFLOP/s,
(5) the kernels of the adjoint grouped by name. Nominal TFLOP/s = the FLOP count of a direct convolution divided by the kernel time."""
import json, os, re, sys
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import trace_report as T

MB = 1e6


def layer_gflop(path):
    out, cur = {}, None
    for l in open(path):
        m = re.match(r"## (bench_\S+)", l)
        if m:
            cur = m.group(1); out[cur] = {}; continue
        m = re.match(r"\| (\d+) [^|]*\|\s*([0-9.]+)\s*\|", l)
        if m and cur and "convolutions" not in l.split("|")[1]:
            out[cur][int(m.group(1))] = float(m.group(2))
    return out


def base(n):
    n = re.sub(r"\s+", " ", n); n = re.sub(r"^void ", "", n); n = re.sub(r"<.*", "", n); n = re.sub(r"\(.*", "", n)
    return re.sub(r"_\d+$", "", n)[:70]


def conv_kernels(call):
    """the convolution kernels of one call in launch order: (time of the main kernel plus the tile kernel before it in us, base name)"""
    out, tile = [], 0.0
    for k in call:
        n = k["name"]
        if "generateWinogradTiles" in n:
            tile += k["dur"] / 1e3
        elif re.search(r"scudnn|implicit_convolve|wgrad|dgrad|winograd_nonfused", n) and "cuda_kernel_" not in n:
            out.append((k["dur"] / 1e3 + tile, base(n))); tile = 0.0
    return out


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    opt = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
    out = opt("--out"); lay = opt("--layers", os.path.join(HERE, "..", "results", "plan_2026-11-28", "UNET2_LAYERS.md"))
    if out in a:
        a.remove(out)
    if lay in a:
        a.remove(lay)
    d = json.load(open(a[0]))
    gf = layer_gflop(lay)
    L = []; P = L.append
    P(f"# JAX float32 causes: tables (job {d.get('slurm_job')} on {d.get('host')})\n")
    gpu = next((r.get("gpu_before", {}).get("gpu") for r in d["runs"] if r.get("gpu_before")), None)
    P(f"GPU: {gpu}\n")
    diag = [r for r in d["runs"] if r["fw"] == "jax" and r["phase"].startswith("diag") and r.get("result", {}).get("ok", True)]
    # ---- 1. algorithms
    P("## 1. Convolutions of the compiled programs (c16_n256 and c64_n64)\n")
    P("Each entry: the number of convolution custom-calls with this cuDNN engine (`algo_id`), the math type and the workspace of the call.\n")
    P("| config | size | program | convolutions | custom-call, dtype, engine, math type, workspace | workspace max (MB) | temp of the program (MB) |\n|---|---|---|---:|---|---:|---:|")
    for r in diag:
        if r["config"] not in ("J", "J32") or r["size"] not in ("bench_c16_n256", "bench_c64_n64"):
            continue
        x = r["result"]; cv = x["convs"]
        c = Counter((e["target"].replace("__cudnn$", ""), e["dtype"], e.get("algo_id"), e.get("math_type")) for e in cv)
        ws = defaultdict(list)
        for e in cv:
            ws[(e["target"].replace("__cudnn$", ""), e["dtype"], e.get("algo_id"), e.get("math_type"))].append(e["workspace_bytes"])
        txt = "<br>".join(f"{n}x {k[0]} {k[1]} engine {k[2]} {k[3]}" for k, n in sorted(c.items(), key=str))
        P(f"| {r['config']} | {r['size']} | {x['program']} | {len(cv)} | {txt} | {max([e['workspace_bytes'] for e in cv] or [0]) / MB:.1f} | {x['analysis'].get('temp_size_in_bytes', 0) / MB:.1f} |")
    # ---- 2. memory stages
    P("\n## 2. Device memory at four stages (peak_bytes_in_use, MB)\n")
    P("The peak counts from the start of the process. `compile` is the compile with the default autotuning (XLA searches the convolution algorithms). `autotune off` is XLA_FLAGS=--xla_gpu_autotune_level=0.\n")
    P("| config | autotune | size | program | inputs | after compile | after first call | after 3 calls | temp of the program | arguments + outputs |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for r in sorted(diag, key=lambda r: (r["config"].replace("a0", ""), r["config"].endswith("a0"), r["size"], r["phase"])):
        x = r["result"]; ms = x["mem_stage"]; an = x["analysis"]
        P(f"| {r['config'].replace('a0', '')} | {'off' if r['config'].endswith('a0') else 'on'} | {r['size']} | {x['program']} | "
          + " | ".join(f"{ms[k]['peak_bytes_in_use'] / MB:.0f}" for k in ("inputs", "after_compile", "after_first_call", "after_3_calls"))
          + f" | {an.get('temp_size_in_bytes', 0) / MB:.1f} | {(an.get('argument_size_in_bytes', 0) + an.get('output_size_in_bytes', 0)) / MB:.1f} |")
    # ---- 3. time
    P("\n## 3. Time of the compiled program (median of 20 calls, host clock, ms)\n")
    P("| size | program | float64 | float64 autotune off | float32 | float32 autotune off | float64 / float32 |\n|---|---|---:|---:|---:|---:|---:|")
    tm = {(r["config"], r["size"], r["result"]["program"]): r["result"]["time"]["median"] * 1e3 for r in diag}
    for sz in ("bench_c16_n256", "bench_c32_n128", "bench_c64_n64", "bench_c128_n32"):
        for pr in ("primal", "adjoint"):
            g = lambda c: tm.get((c, sz, pr))
            f = lambda v: "-" if v is None else f"{v:.2f}"
            P(f"| {sz} | {pr} | {f(g('J'))} | {f(g('Ja0'))} | {f(g('J32'))} | {f(g('J32a0'))} | {f(g('J') / g('J32') if g('J') and g('J32') else None)} |")
    # ---- 4. per layer
    prof = {}
    for r in d["runs"]:
        if r["phase"].startswith("prof") and r.get("result", {}).get("trace_csv"):
            call, warn = T.middle_call(T.parse(r["result"]["trace_csv"]))
            if call:
                prof[(r["fw"], r["config"], r["size"], r["phase"])] = call
    P("\n## 4. Convolution kernels of the primal, layer by layer\n")
    P("Time in us. For JAX float32 the time includes the Winograd tile kernel before the convolution kernel. TFLOP/s is nominal: the FLOP count of a direct convolution (UNET2_LAYERS.md) divided by the time. "
      "STADE: the kernels of the generated code in launch order, restricted to the convolution kernels (names with `_t`, `_m16_t`, `_m32_t`), the other STADE kernels are not listed.\n")
    for sz in ("bench_c16_n256", "bench_c64_n64"):
        j64 = conv_kernels(prof.get(("jax", "J", sz, "prof_primal"), []))
        j32 = conv_kernels(prof.get(("jax", "J32", sz, "prof_primal"), []))
        s32 = [(k["dur"] / 1e3, base(k["name"])) for k in prof.get(("stade", "S", sz, "prof_primal"), []) if T.family(k["name"]) in ("twin_small", "twin_64")]
        s64 = [(k["dur"] / 1e3, base(k["name"])) for k in prof.get(("stade", "C", sz, "prof_primal"), []) if T.family(k["name"]) in ("twin_small", "twin_64")]
        P(f"### {sz}  (JAX kernels: float64 {len(j64)}, float32 {len(j32)}; STADE kernels: float64 {len(s64)}, float32 {len(s32)})\n")
        P("| layer | GFLOP | JAX f64 us | f64 TFLOP/s | JAX f32 us | f32 TFLOP/s | JAX f32 kernel | f64 time / f32 time | STADE f32 us | STADE f32 TFLOP/s |\n|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")
        tot = [0.0] * 4
        for i in range(1, 11):
            g = gf[sz][i]
            a64 = j64[i - 1] if len(j64) >= i else (None, "")
            a32 = j32[i - 1] if len(j32) >= i else (None, "")
            st = s32[i - 1] if len(s32) == 10 else (None, "")
            fm = lambda v, nd=1: "-" if v is None else f"{v:.{nd}f}"
            tf = lambda t: None if t is None else g / t * 1e3
            P(f"| {i} | {g:.3f} | {fm(a64[0])} | {fm(tf(a64[0]), 2)} | {fm(a32[0])} | {fm(tf(a32[0]), 2)} | {a32[1]} | {fm(a64[0] / a32[0] if a64[0] and a32[0] else None, 2)} | {fm(st[0])} | {fm(tf(st[0]), 2)} |")
            for n, v in enumerate((a64[0], a32[0], st[0])):
                tot[n] += v or 0
        P(f"| all | {sum(gf[sz][i] for i in range(1, 11)):.3f} | {tot[0]:.1f} | {sum(gf[sz][i] for i in range(1, 11)) / tot[0] * 1e3 if tot[0] else 0:.2f} | {tot[1]:.1f} | {sum(gf[sz][i] for i in range(1, 11)) / tot[1] * 1e3 if tot[1] else 0:.2f} | | {tot[0] / tot[1] if tot[1] else 0:.2f} | {tot[2]:.1f} | {sum(gf[sz][i] for i in range(1, 11)) / tot[2] * 1e3 if tot[2] else 0:.2f} |\n")
    # ---- 5. adjoint
    P("## 5. Kernels of the JAX adjoint, grouped by name (middle call of 3, us)\n")
    for sz in ("bench_c16_n256", "bench_c64_n64"):
        for cfg in ("J", "J32"):
            call = prof.get(("jax", cfg, sz, "prof_adjoint"))
            if not call:
                continue
            g = defaultdict(lambda: [0, 0.0])
            for k in call:
                if T.family(k["name"]) == "memop":
                    continue
                b = base(k["name"]); g[b][0] += 1; g[b][1] += k["dur"] / 1e3
            tot = sum(v[1] for v in g.values())
            P(f"### {cfg} {sz}: {tot:.0f} us in {sum(v[0] for v in g.values())} kernels\n")
            P("| kernel | launches | time us | share |\n|---|---:|---:|---:|")
            for b, (n, t) in sorted(g.items(), key=lambda kv: -kv[1][1])[:8]:
                P(f"| {b} | {n} | {t:.0f} | {t / tot * 100:.0f} % |")
            P("")
    # ---- 6. memory against STADE
    f32 = opt("--f32")
    if f32:
        if f32 in a:
            a.remove(f32)
        import f32_report as F
        st, _, _, _ = F.collect([f32])
        P("\n## 6. STADE memory against the JAX program (autotune off)\n")
        P("STADE exact (arrays alive in the pool plus bytes one call allocates, from the Float32 job) against two JAX readings of this job: the peak of the process with the default autotuning, and the peak after three calls with autotune off. "
          "With autotune off JAX may pick other algorithms (see section 3: the adjoint in float64 is 4 times slower), so the second reading is the memory of another program.\n")
        P("| precision | size | program | STADE exact (MB) | JAX peak, autotune on (MB) | gap | JAX peak, autotune off (MB) | gap |\n|---|---|---|---:|---:|---:|---:|---:|")
        pk = {(r["config"], r["size"], r["result"]["program"]): r["result"]["mem_stage"]["after_3_calls"]["peak_bytes_in_use"] / MB for r in diag}
        for prec, sc, jc in (("Float64", "C", "J"), ("Float32", "S", "J32")):
            for sz in ("bench_c16_n256", "bench_c64_n64"):
                for pr, ph, ek in (("primal", "mem_primal", "peak_exact_primal_mb"), ("adjoint", "mem_adjoint", "peak_exact_adjoint_mb")):
                    sv = st.get((sc, ph), {}).get(sz, {}).get(ek)
                    on, off = pk.get((jc, sz, pr)), pk.get((jc + "a0", sz, pr))
                    if sv and on and off:
                        P(f"| {prec} | {sz} | {pr} | {sv:.1f} | {on:.0f} | {sv / on:.3f} | {off:.0f} | {sv / off:.3f} |")
    text = "\n".join(L) + "\n"
    if out:
        open(out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
