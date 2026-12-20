"""fm_jax_profile.py: per-kernel device time of the JAX gradient and of the JAX training step of fm_jax_train.py (the task of jobs TR1 and TR2).
   python fm_jax_profile.py NB N_H
Two targets: `grad` (jit of value_and_grad of the loss for the 8 weights, fixed batch) and `step` (the whole training step: batch draw, gradient, Adam).
Each target runs 5 warm-up calls and then 20 calls under jax.profiler.trace. The trace is read with jax.profiler.ProfileData.
The output has, for each target, the device time per call by kernel name and by line of the device plane, the number of launches per call, and a summary of the optimized HLO
(the fusions with their kind and the operations inside, and the library calls). Prints one JSON line.
PROFILE_PLANE_PREFIX (default /device:GPU) selects the plane. The test on a CPU uses /host:CPU."""
import collections, glob, json, os, re, sys, tempfile
import numpy as np
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fm_jax_train as T

CALLS = 20
PREFIX = os.environ.get("PROFILE_PLANE_PREFIX", "/device:GPU")


def hlo_summary(compiled_text):
    """fusions: name -> kind and the set of operations inside; custom calls: the targets."""
    comps = {}
    cur = None
    for line in compiled_text.splitlines():
        m = re.match(r"^(?:ENTRY )?%?([\w.\-]+) .*\{\s*$", line)
        if m and "=" not in line.split("{")[0].split("(")[0]:
            cur = m.group(1); comps[cur] = []
            continue
        if line.strip() == "}":
            cur = None; continue
        if cur is not None:
            m = re.match(r"^\s*(?:ROOT )?%?([\w.\-]+) = \S+ ([a-z\-]+)\(", line)
            if m:
                comps[cur].append(m.group(2))
    fus = {}
    calls = []
    for line in compiled_text.splitlines():
        m = re.match(r"^\s*(?:ROOT )?%?([\w.\-]+) = .*? fusion\(.*kind=(\w+), calls=%?([\w.\-]+)", line)
        if m:
            ops = [o for o in comps.get(m.group(3), []) if o not in ("parameter", "constant", "bitcast", "tuple", "get-tuple-element", "broadcast", "reshape", "copy")]
            c = collections.Counter(ops)
            fus[m.group(1)] = {"kind": m.group(2), "ops": dict(c)}
        m = re.search(r"custom-call\(.*custom_call_target=\"([^\"]+)\"", line)
        if m:
            nm = re.match(r"^\s*(?:ROOT )?%?([\w.\-]+) =", line)
            calls.append({"name": nm.group(1) if nm else "?", "target": m.group(1)})
    return {"fusions": fus, "custom_calls": calls}


def read_trace(d):
    f = glob.glob(os.path.join(d, "**", "*.xplane.pb"), recursive=True)[0]
    pd = jax.profiler.ProfileData.from_file(f)
    out = {"planes": [pl.name for pl in pd.planes], "lines": {}}
    for pl in pd.planes:
        if not pl.name.startswith(PREFIX):
            continue
        for ln in pl.lines:
            agg = collections.defaultdict(lambda: [0, 0.0])
            for ev in ln.events:
                e = agg[ev.name]; e[0] += 1; e[1] += ev.duration_ns
            rows = [{"name": k[:90], "calls_per_run": v[0] / CALLS, "ms_per_run": v[1] / 1e6 / CALLS} for k, v in agg.items()]
            rows.sort(key=lambda r: -r["ms_per_run"])
            out["lines"][pl.name + " | " + ln.name] = {"total_ms_per_run": sum(r["ms_per_run"] for r in rows), "events_per_run": sum(r["calls_per_run"] for r in rows), "top": rows[:30]}
    return out


def run_target(name, f, args):
    for _ in range(5):
        jax.block_until_ready(f(*args))
    d = tempfile.mkdtemp()
    with jax.profiler.trace(d):
        for _ in range(CALLS):
            jax.block_until_ready(f(*args))
    r = read_trace(d)
    try:
        r["hlo"] = hlo_summary(f.lower(*args).compile().as_text())
    except Exception as e:
        r["hlo_error"] = repr(e)[:300]
    return r


def main():
    nb, n_h = int(sys.argv[1]), int(sys.argv[2])
    steps = 10000
    train_step, grad_only = T.make_fns(nb, n_h, steps)
    rng = np.random.default_rng(7)
    P = {k: jnp.asarray(v) for k, v in T.init_params(rng, n_h).items()}
    zeros = {k: jnp.zeros_like(v) for k, v in P.items()}
    x0, x1, tt = T.draw(jax.random.PRNGKey(77), nb)
    res = {"jax": jax.__version__, "devices": [str(d) for d in jax.devices()], "nb": nb, "n_h": n_h, "calls": CALLS, "prefix": PREFIX}
    res["grad"] = run_target("grad", grad_only, (P, x0, x1, tt))
    res["step"] = run_target("step", train_step, (P, zeros, zeros, jax.random.PRNGKey(1), jnp.float64(5.0)))
    print(json.dumps(res))


main()
