"""Builds the payload of one fixed-point device-validation job: STADE.jl and the tests with the fixed-point corpora in a bundle, and the kernel names to run.
Usage: python3 build_fp_device_job.py OUTDIR "NAME NAME ..." [--src REPO_DIR] [--hard-s N]
Writes OUTDIR/job.json. Submit it with cluster/go.sh. --src is a repository directory with src/ and test/ (default: this repository)."""
import argparse, base64, os, shutil, subprocess, json
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(PKG, "..", ".."))
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("names"); ap.add_argument("--hard-s", type=int, default=6600); ap.add_argument("--src", default=REPO)
o = ap.parse_args()
out = os.path.abspath(o.out); B = out + "/bundle"
shutil.rmtree(B, ignore_errors=True); os.makedirs(B + "/src"); os.makedirs(B + "/test")
shutil.copy(f"{o.src}/src/STADE.jl", B + "/src/STADE.jl")
for f in os.listdir(f"{o.src}/test"):
    p = f"{o.src}/test/{f}"
    if os.path.isfile(p) and f.endswith(".jl"): shutil.copy(p, f"{B}/test/{f}")
for d in os.listdir(f"{o.src}/test"):
    if d.endswith("-corpus") and d != "val-corpus" and os.path.isdir(f"{o.src}/test/{d}"):
        shutil.copytree(f"{o.src}/test/{d}", f"{B}/test/{d}", ignore=shutil.ignore_patterns("*.yaml", "*.out", "*.log"))
subprocess.check_call(["tar", "cJf", out + "/bundle.tgz", "-C", B, "."], env=dict(os.environ, XZ_OPT="-9e"))
drv = open(f"{PKG}/cluster/fp_device_driver.jl").read()
for t, v in (("__TGZ__", base64.b64encode(open(out + "/bundle.tgz", "rb").read()).decode()), ("__HARD_S__", str(o.hard_s)), ("__NAMES__", o.names)):
    drv = drv.replace(t, v)
json.dump({"input": {"_script": drv, "_topology": "gpu_v100"}}, open(out + "/job.json", "w"))
print("job.json", os.path.getsize(out + "/job.json") // 1024, "KB; names:", o.names)
