#!/usr/bin/env python3
"""Builds a payload for the topology cpu_parallel_rome: the CPU validators of the route-gate change, run in parallel on one node of the rome partition.

The payload carries a copy of the tree (src, test, claude, Project.toml, Manifest.toml), the STADE.jl of the last commit as the baseline of the byte-identity
task, one shell script for each task and a Julia driver. The driver unpacks the tree under $WORK, runs the tasks with xargs -P (one core each, the longest
first) and prints ONE JSON line: the exit code, the time, the count of "ok" lines and the "FAIL" lines of each task.

A validator that takes hours alone is cut in slices: validate_contraction, validate_adjoint_contraction and validate_jacc_contraction run their units in one
task and their sabotage cases in slices of a few cases. The long files of the other validators run whole.

Usage: make_rome_job.py OUT.json [--tasks NAME,NAME,...] [--timeout SECONDS]
"""
import argparse, base64, io, json, os, subprocess, sys, tarfile

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tasks", default="")
ap.add_argument("--timeout", type=int, default=9000)
ap.add_argument("--stade-head", action="store_true", help="put the STADE.jl of the last commit in the tree: a baseline run of the same tests")
ap.add_argument("--repo", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
o = ap.parse_args()
repo = o.repo

def julia_e(file, call):
    # run one function of a validator in its own process: PROGRAM_FILE differs, so the file's own main does not run
    return f"julia --startup-file=no -e 'include(\"{file}\"); exit(({call}) == 0 ? 0 : 1)'"

tasks = {}   # name -> shell command run in the copy of the test directory
whole = ["validate_corpus", "validate_zerotrip", "validate_offload", "validate_house_rules", "validate_seed_stable", "validate_seed_private",
         "validate_shared_private", "validate_cublas", "validate_cublas_batched", "validate_coarsen", "validate_split", "validate_ownership",
         "validate_jacc_split", "validate_jacc_warp", "validate_jacc_dead_pops", "validate_conv_contraction", "validate_colblock", "validate_rowblock",
         "validate_merge_accum", "validate_primal_outputs", "validate_keep_forward", "validate_fresh_gradient", "validate_reuse_stored",
         "validate_dead_stack", "validate_corpus_flags", "validate_gpu_arglayout", "validate_gpu_callees", "validate_inbounds", "validate_baseline_attempts",
         "validate_reserved_names", "validate_nested_names", "validate_freeze_names", "validate_shadow_names", "validate_sabotage_anchors", "validate_conv_gather"]
for n in whole:
    if os.path.exists(os.path.join(repo, "test", n + ".jl")):
        tasks[n] = f"julia --startup-file=no {n}.jl"
# sliced validators
def sliced(name, fn, ncases, step, extra=()):
    tasks[f"{name}_units"] = julia_e(f"{name}.jl", f"{fn}(phases = (:units,))")
    for e in extra:
        tasks[f"{name}_{e}"] = julia_e(f"{name}.jl", f"{fn}(phases = (:{e},))")
    for a in range(1, ncases + 1, step):
        b = min(a + step - 1, ncases)
        tasks[f"{name}_sab_{a}_{b}"] = julia_e(f"{name}.jl", f"{fn}(phases = (:sabotage,), slice = {a}:{b})")
sliced("validate_contraction", "validate_contraction", 85, 6)
sliced("validate_adjoint_contraction", "validate_adjoint_contraction", 80, 6)
sliced("validate_jacc_contraction", "validate_jacc_contraction", 25, 5, extra=("launch",))
# the gate test: one process for each backend (the two CPU shims cannot share a process) and the sabotage cases
tasks["validate_contraction_gate_cuda"] = "julia --startup-file=no validate_contraction_gate.jl cuda"
tasks["validate_contraction_gate_jacc"] = "julia --startup-file=no validate_contraction_gate.jl jacc"
tasks["validate_contraction_gate_sab"] = "julia --startup-file=no -e 'push!(ARGS, \"cuda\"); include(\"validate_contraction_gate.jl\"); exit(gate_sabotage() == 0 ? 0 : 1)'"
# byte identity of the generated GPU text: the commit before (switch default 0) against the tree, with the new rule and with STADE_TILE_GATE=0
CMP_PY = """import sys
D = sys.argv[1]
def secs(f):
    d = {}; cur = None
    for l in open(f):
        if l.startswith("## "): cur = l.strip(); d[cur] = []
        elif cur: d[cur].append(l)
    return d
b = secs(D + "/before.txt"); n = secs(D + "/new.txt"); o = secs(D + "/old.txt")
print("sections", len(b), len(n), len(o))
for lab, x in (("new rule vs commit", n), ("STADE_TILE_GATE=0 vs commit", o)):
    ch = sorted(set(k.split()[1] for k in b if b[k] != x.get(k)))
    print("SUMMARY", lab, "changed kernels:", " ".join(ch))
    print("ok", lab, len(ch), "kernels differ")
"""
tasks["dump_identity"] = "bash -c 'D=$LOGS/dump_id; mkdir -p $D; julia --startup-file=no dump_gpu_text.jl $TREE/base/STADE.jl $D/before.txt > $D/b.log 2>&1 & julia --startup-file=no dump_gpu_text.jl ../src/STADE.jl $D/new.txt > $D/n.log 2>&1 & STADE_TILE_GATE=0 julia --startup-file=no dump_gpu_text.jl ../src/STADE.jl $D/old.txt > $D/o.log 2>&1 & wait; python3 $TREE/tasks/cmp_dump.py $D'"

if o.tasks:
    keep = set(o.tasks.split(","))
    tasks = {k: v for k, v in tasks.items() if k in keep}
    assert tasks, "no task selected"

# the longest tasks first: the whole-file validators, then the slices
heavy = ["validate_coarsen", "validate_split", "validate_jacc_split", "validate_corpus_flags", "validate_corpus", "validate_zerotrip", "validate_conv_contraction",
         "validate_reuse_stored", "validate_primal_outputs", "validate_colblock", "validate_ownership", "validate_contraction_gate_sab", "dump_identity"]
order = [t for t in heavy if t in tasks] + [t for t in tasks if t not in heavy]

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    def add_file(src, arc):
        t.add(src, arcname=arc)
    for d in ("src", "test", "claude"):
        for root, dirs, files in os.walk(os.path.join(repo, d)):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for f in files:
                p = os.path.join(root, f)
                rel = os.path.relpath(p, repo)
                # derived files of earlier runs are not part of the tree
                if rel.startswith("test/val-corpus/") and (f.endswith("_b.jl") or f.endswith("_d.jl") or f.endswith("_hv.jl") or f.endswith(".yaml")):
                    continue
                if rel == "src/STADE.jl" and o.stade_head:
                    hb = subprocess.check_output(["git", "-C", repo, "show", "HEAD:src/STADE.jl"])
                    ti = tarfile.TarInfo("tree/STADE.jl/src/STADE.jl"); ti.size = len(hb); ti.mode = 0o644
                    t.addfile(ti, io.BytesIO(hb))
                    continue
                add_file(p, "tree/STADE.jl/" + rel)
    for f in ("Project.toml", "Manifest.toml"):
        add_file(os.path.join(repo, f), "tree/STADE.jl/" + f)
    base = subprocess.check_output(["git", "-C", repo, "show", "HEAD:src/STADE.jl"])
    ti = tarfile.TarInfo("tree/base/STADE.jl"); ti.size = len(base); ti.mode = 0o644
    t.addfile(ti, io.BytesIO(base))
    def add_text(arc, text, mode=0o755):
        b = text.encode(); ti = tarfile.TarInfo(arc); ti.size = len(b); ti.mode = mode
        t.addfile(ti, io.BytesIO(b))
    for name, cmd in tasks.items():
        add_text(f"tree/tasks/cmd_{name}.sh", f'''s=$(date +%s)
W="$LOGS/w_{name}"; rm -rf "$W"; mkdir -p "$W"; cp -r "$TREE/STADE.jl" "$W/STADE.jl"; cd "$W/STADE.jl/test"
env X=1 {cmd} > "$LOGS/{name}.log" 2>&1
rc=$?
echo "$rc $(( $(date +%s) - s ))" > "$LOGS/{name}.exit"
rm -rf "$W"
''')
    add_text("tree/tasks/cmp_dump.py", CMP_PY, 0o644)
    add_text("tree/tasks/order.txt", "\n".join(order) + "\n")
    add_text("tree/tasks/run.sh", f'''#!/usr/bin/env bash
# usage: run.sh TREE LOGS NP
export TREE=$1 LOGS=$2
mkdir -p "$LOGS"
cat "$TREE/tasks/order.txt" | xargs -P $3 -I{{}} bash -c 'timeout {o.timeout} bash "$TREE/tasks/cmd_{{}}.sh"'
''')
payload = base64.b64encode(buf.getvalue()).decode()

driver = r'''using Base64
using JSON3
const PAYLOAD_B64 = "__PAYLOAD__"
function sh(cmd)
    try strip(read(pipeline(ignorestatus(`bash -c $cmd`); stderr = stdout), String)) catch e "ERR " * first(split(sprint(showerror, e), "\n")) end
end
t_start = time()
work = get(ENV, "WORK", "/tmp")
root = joinpath(work, "stade_rome", "run_" * string(round(Int, time())))
mkpath(root)
write(joinpath(root, "payload.tgz"), base64decode(PAYLOAD_B64))
run(`tar -xzf $(joinpath(root, "payload.tgz")) -C $root`)
tree = joinpath(root, "tree"); logs = joinpath(root, "logs")
np = something(tryparse(Int, sh("nproc")), 1)
np = min(np, 110)
t_run = time()
run(pipeline(ignorestatus(`bash $(joinpath(tree, "tasks", "run.sh")) $tree $logs $np`); stdout = devnull, stderr = devnull))
run_s = time() - t_run
names = filter(!isempty, split(read(joinpath(tree, "tasks", "order.txt"), String), "\n"))
tasks = Dict{String,Any}()
failed = Dict{String,Any}()
function lastlines(p, n)
    isfile(p) || return ""
    ls = filter(!isempty, split(read(p, String), "\n"))
    join(ls[max(1, end - n + 1):end], "\n")
end
for n in names
    ex = joinpath(logs, n * ".exit")
    rc = nothing; secs = nothing
    if isfile(ex)
        parts = split(strip(read(ex, String)))
        rc = tryparse(Int, parts[1]); secs = length(parts) > 1 ? tryparse(Int, parts[2]) : nothing
    end
    lg = joinpath(logs, n * ".log")
    lines = isfile(lg) ? split(read(lg, String), "\n") : String[]
    nok = count(l -> startswith(l, "ok"), lines)
    fails = [first(l, 300) for l in lines if startswith(l, "FAIL")]
    summ = [first(l, 400) for l in lines if startswith(l, "SUMMARY")]
    tasks[String(n)] = Dict("rc" => rc, "s" => secs, "ok_lines" => nok, "n_fail_lines" => length(fails), "last" => lastlines(lg, 1))
    isempty(summ) || (tasks[String(n)]["summary"] = summ)
    if rc != 0 || !isempty(fails)
        failed[String(n)] = Dict("rc" => rc, "fail_lines" => fails[1:min(end, 30)], "tail" => lastlines(lg, 25))
    end
end
res = Dict{String,Any}()
res["host"] = sh("hostname"); res["julia"] = string(VERSION); res["nproc"] = np
res["root"] = root
res["run_s"] = run_s; res["total_s"] = time() - t_start
res["n_tasks"] = length(names); res["n_failed"] = length(failed)
res["failed"] = failed
res["tasks"] = tasks
println(JSON3.write(res))
'''.replace("__PAYLOAD__", payload)
json.dump({"input": {"_script": driver, "_topology": "cpu_parallel_rome"}}, open(o.out, "w"))
print(o.out, os.path.getsize(o.out), "bytes,", len(tasks), "tasks")
