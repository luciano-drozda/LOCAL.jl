"""Builds the payload of one job of the checkpoint study (PLAN_checkpoint_memory.md): kernels burgers2d_multi and burgers2d_multi_inline, STADE and JAX.
Usage: STADE_SRC=/path/to/src/STADE.jl python3 make_checkpoint_job.py OUTDIR CASES.json [--standin] [--limit-min N] [--jax-tmo S] [--gpu-wait S]
CASES.json:
  {"stade": [[CONFIG, KERNEL, CHECKPOINT, "phases", [SIZE, ...]], ...],   one STADE script for each entry; CHECKPOINT is true or false
   "jax": [["Jn" or "Jp" or "JkK", n, P, "phases"], ...]}                 JAX runs the kernel burgers2d_multi
A SIZE is [n, P, ck] (ck = 0 without checkpoints) or a label of tools/inputs.jl ("tiny!" also checks the device against the CPU).
--standin turns the STADE scripts into CPU scripts (tools/cpu_standin.py), for a test of the job chain without a GPU.
Result: OUTDIR/job/job.json. Submit it with cluster/go.sh."""
import argparse, json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.normpath(os.path.join(HERE, ".."))
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("cases"); ap.add_argument("--standin", action="store_true"); ap.add_argument("--limit-min", type=int, default=120); ap.add_argument("--jax-tmo", type=int, default=900)
ap.add_argument("--gpu-wait", type=int, default=0)
o = ap.parse_args()
C = json.load(open(o.cases)); out = os.path.abspath(o.out)
shutil.rmtree(out, ignore_errors=True); os.makedirs(out + "/all")


def label(n, p, ck):
    return f"n{n}_p{p}_ck{ck}"


def script(cfg, kernel, sizes, ckpt):
    env = dict(os.environ, STADE_CKPT="1" if ckpt else "0")
    d = f"{out}/gen{cfg}"
    subprocess.run(["julia", "--startup-file=no", f"{PKG}/gpu/make_scripts.jl", d, f"{kernel}:cuda:0:" + "+".join(sizes)], env=env, check=True,
                   stdout=open(f"{out}/gen{cfg}.log", "w"), stderr=subprocess.STDOUT)
    src = f"{d}/{kernel}.cuda.f0.jl"
    if o.standin:
        subprocess.run([sys.executable, f"{HERE}/cpu_standin.py", src, f"{out}/all/{kernel}_{cfg}.jl"], check=True)
    else:
        shutil.copy(src, f"{out}/all/{kernel}_{cfg}.jl")


plan = []
for cfg, kernel, ckpt, phases, sizes in C.get("stade", []):
    script(cfg, kernel, [s if isinstance(s, str) else label(*s) for s in sizes], ckpt)
    plan.append(("stade", cfg, kernel, "-", phases))
for cfg, n, p, phases in C.get("jax", []):
    plan.append(("jax", cfg, "burgers2d_multi", label(n, p, 0), phases))
with open(f"{out}/plan.tsv", "w") as f:
    f.write("".join("\t".join(r) + "\n" for r in plan))
subprocess.run(["bash", f"{PKG}/cluster/make_roles.sh", out, " ".join(sorted({r[2] for r in plan}))], check=True)
subprocess.run([sys.executable, f"{PKG}/cluster/build_job.py", f"{out}/job", "--stade-dir", out, "--roles", out, "--plan-file", f"{out}/plan.tsv",
                "--limit-min", str(o.limit_min), "--jax-tmo", str(o.jax_tmo), "--gpu-wait", str(o.gpu_wait)], check=True)
