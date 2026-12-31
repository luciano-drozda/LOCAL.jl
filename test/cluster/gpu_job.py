#!/usr/bin/env python3
"""Builds the job that compiles and runs random kernels on one GPU. See README.md in this folder.

The job carries src/STADE.jl, the kernel generator (random_lib.jl), the CPU stand-in, the kernels of random-corpus and gpu_child.jl. With --control-ref it
also carries the STADE.jl of an old commit, which shows that the harness sees a known defect. Read the result with report.py.

Usage: gpu_job.py OUT [--seeds FIRST:LAST | --list S1,S2,...] [--budget SECONDS] [--control-ref REF [--control-filter NAME]] [--script]
"""
import argparse, base64, glob, io, json, os, subprocess, tarfile

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--seeds", default="100001:100840")
ap.add_argument("--list", default="", help="these seeds only, in one child process")
ap.add_argument("--budget", type=int, default=6000, help="seconds; keep it below the time limit of the partition")
ap.add_argument("--control-ref", default="", help="a commit with a known defect")
ap.add_argument("--control-filter", default="", help="the control runs the corpus files whose name holds this text")
ap.add_argument("--script", action="store_true", help="write the Julia script itself, for a machine without the job relay")
ap.add_argument("--repo", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
o = ap.parse_args()
repo = os.path.abspath(o.repo)
here = os.path.dirname(os.path.abspath(__file__))
first, last = (int(x) for x in o.seeds.split(":"))
seeds = [str(int(s)) for s in o.list.split(",") if s]

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    corpus = [os.path.relpath(p, repo) for p in sorted(glob.glob(os.path.join(repo, "test", "random-corpus", "*.jl")))]
    for rel in ["src/STADE.jl", "test/random_lib.jl", "test/ownership_shim.jl"] + corpus:
        t.add(os.path.join(repo, rel), arcname=rel)
    t.add(os.path.join(here, "gpu_child.jl"), arcname="gpu_child.jl")
    if o.control_ref:
        old = subprocess.check_output(["git", "-C", repo, "show", o.control_ref + ":src/STADE.jl"])
        info = tarfile.TarInfo("old/STADE.jl"); info.size = len(old); info.mode = 0o644
        t.addfile(info, io.BytesIO(old))

s = open(os.path.join(here, "gpu_parent.jl")).read()
fields = {"BUDGET": str(o.budget), "FIRST": str(first), "LAST": str(last), "LIST": ",".join(seeds), "CONTROL": "true" if o.control_ref else "false",
          "FILTER": o.control_filter, "PAYLOAD": base64.b64encode(buf.getvalue()).decode()}
for k, v in fields.items():
    s = s.replace("@" + k + "@", v)
if o.script:
    open(o.out, "w").write(s)
else:
    json.dump({"input": {"_script": s, "_topology": "gpu_v100"}}, open(o.out, "w"))
print(o.out, os.path.getsize(o.out), "bytes")
