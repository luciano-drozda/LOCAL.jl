"""Builds the payload of one job of the checkpoint study (PLAN_checkpoint_memory.md): kernel burgers2d_multi, STADE and JAX.
Usage: STADE_SRC=/path/to/src/STADE.jl python3 make_checkpoint_job.py OUTDIR CASES.json [--standin] [--limit-min N] [--jax-tmo S]
CASES.json:
  {"verify": true,                                  the STADE device result against the CPU on the tiny sizes (configs V0 and V1)
   "stade_phases": "mem_adjoint",                   phases of the configs S0 and S1
   "jax_phases": "mem_adjoint,diag_adjoint",
   "S0": [[n, P], ...],                             STADE without checkpoints
   "S1": [[n, P, ck], ...],                         STADE with checkpoint = true
   "jax": [["Jn" or "Jp" or "JkK", n, P], ...]}
--standin turns the STADE scripts into CPU scripts (tools/cpu_standin.py), for a test of the job chain without a GPU.
Result: OUTDIR/job/job.json. Submit it with cluster/go.sh."""
import argparse, json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.normpath(os.path.join(HERE, ".."))
K = "burgers2d_multi"
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("cases"); ap.add_argument("--standin", action="store_true"); ap.add_argument("--limit-min", type=int, default=120); ap.add_argument("--jax-tmo", type=int, default=900)
o = ap.parse_args()
C = json.load(open(o.cases)); out = os.path.abspath(o.out)
shutil.rmtree(out, ignore_errors=True); os.makedirs(out + "/all")


def label(n, p, ck):
    return f"n{n}_p{p}_ck{ck}"


def script(cfg, sizes, ckpt):
    env = dict(os.environ, STADE_CKPT="1" if ckpt else "0")
    d = f"{out}/gen{cfg}"
    subprocess.run(["julia", "--startup-file=no", f"{PKG}/gpu/make_scripts.jl", d, f"{K}:cuda:0:" + "+".join(sizes)], env=env, check=True,
                   stdout=open(f"{out}/gen{cfg}.log", "w"), stderr=subprocess.STDOUT)
    src = f"{d}/{K}.cuda.f0.jl"
    if o.standin:
        subprocess.run([sys.executable, f"{HERE}/cpu_standin.py", src, f"{out}/all/{K}_{cfg}.jl"], check=True)
    else:
        shutil.copy(src, f"{out}/all/{K}_{cfg}.jl")


plan = []
if C.get("verify"):
    for cfg, size, ckpt in (("V0", "tiny!", False), ("V1", "tiny_ck3!", True)):
        script(cfg, [size], ckpt); plan.append(("stade", cfg, K, "-", "time"))
if C.get("S0"):
    script("S0", [label(n, p, 0) for n, p in C["S0"]], False); plan.append(("stade", "S0", K, "-", C["stade_phases"]))
if C.get("S1"):
    script("S1", [label(n, p, ck) for n, p, ck in C["S1"]], True); plan.append(("stade", "S1", K, "-", C["stade_phases"]))
for cfg, n, p in C.get("jax", []):
    plan.append(("jax", cfg, K, label(n, p, 0), C["jax_phases"]))
with open(f"{out}/plan.tsv", "w") as f:
    f.write("".join("\t".join(r) + "\n" for r in plan))
subprocess.run(["bash", f"{PKG}/cluster/make_roles.sh", out, K], check=True)
subprocess.run([sys.executable, f"{PKG}/cluster/build_job.py", f"{out}/job", "--stade-dir", out, "--roles", out, "--plan-file", f"{out}/plan.tsv",
                "--limit-min", str(o.limit_min), "--jax-tmo", str(o.jax_tmo)], check=True)
