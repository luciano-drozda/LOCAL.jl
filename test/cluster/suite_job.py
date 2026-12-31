#!/usr/bin/env python3
"""Builds the job that runs the full CPU test suite in parallel on one node. See README.md in this folder.

The job carries a copy of the tree (src, test, claude, Project.toml, Manifest.toml), the STADE.jl of a base commit for the text comparison task, one shell
script for each task and a Julia driver. The driver unpacks the tree under $WORK, runs the tasks with xargs -P (one core each, the longest first) and prints
ONE JSON line: the exit code, the time, the count of "ok" lines and the "FAIL" lines of each task. Read that line with report.py.

A validator that takes hours alone runs in slices. The case counts of the three sliced files are below: raise a count when you add a sabotage case.

Usage: suite_job.py OUT [--tasks NAME,NAME,...] [--base REF] [--script]
"""
import argparse, base64, io, json, os, subprocess, sys, tarfile

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tasks", default="")
ap.add_argument("--timeout", type=int, default=9000)
ap.add_argument("--base", default="HEAD", help="the commit whose STADE.jl the dump_identity task compares with")
ap.add_argument("--script", action="store_true", help="write the Julia script itself, for a machine without the job relay")
ap.add_argument("--repo", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
o = ap.parse_args()
repo = os.path.abspath(o.repo)
# the job packs these folders, so an output in one of them would be packed into the next job
assert not any(os.path.abspath(o.out).startswith(os.path.join(repo, d) + os.sep) for d in ("src", "test", "claude")), "write OUT outside src, test and claude"

def julia_e(file, call):
    # run one function of a validator in its own process: PROGRAM_FILE differs, so the file's own main does not run
    return f"julia --startup-file=no -e 'include(\"{file}\"); exit(({call}) == 0 ? 0 : 1)'"

SLICE_ENV = {}
tasks = {}   # name -> shell command run in the copy of the test directory
# every validator of the folder; the sliced ones are added below and the two that need a real GPU are left out
whole = sorted(f[:-3] for f in os.listdir(os.path.join(repo, "test")) if f.startswith("validate_") and f.endswith(".jl")
               and f[:-3] not in ("validate_contraction", "validate_adjoint_contraction", "validate_jacc_contraction", "validate_contraction_gate",
                                  "validate_corpus_gpu", "validate_fixedpoint_device"))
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

import re
def labels(name):
    t = open(os.path.join(repo, "test", name + ".jl")).read()
    env = {"validate_checkpoint": r'^        \("((?:[^"\\]|\\.)*)", ', "validate_fixedpoint": r'^            \("((?:[^"\\]|\\.)*)", '}[name]
    start = t.index("function ckv_sabotage") if name == "validate_checkpoint" else 0
    return [m.group(1) for m in re.finditer(env, t[start:], re.M)]
OPTIN = ("adjoint_split", "adjoint_split_cuda_cpu", "adjoint_split_jacc_cpu", "checkpoint_gpu_cpu", "checkpoint_hvp", "fixedpoint_fuzz",
         "fixedpoint_gpu_cpu", "fixedpoint_hvp", "fixedpoint_tangent_hvp", "mod_collide")
for n in OPTIN:
    tasks[f"optin_{n}"] = f"julia --startup-file=no validate_{n}.jl --sabotage"
for name, var, step in (("validate_checkpoint", "CKV_SAB", 6), ("validate_fixedpoint", "FPV_SAB_ONLY", 8)):
    ls = labels(name)
    assert ls and not any("|" in l for l in ls), name
    print(name, len(ls), "labels")
    for k, a in enumerate(range(0, len(ls), step)):
        env = dict(var=var, val="|".join(ls[a:a + step]))
        SLICE_ENV[f"optin_{name[9:]}_{k}"] = env
        tasks[f"optin_{name[9:]}_{k}"] = f'bash -c \'{var}="$(cat $TREE/tasks/slice_optin_{name[9:]}_{k}.txt)" julia --startup-file=no {name}.jl --sabotage\''


if o.tasks:
    keep = set(o.tasks.split(","))
    tasks = {k: v for k, v in tasks.items() if k in keep}
    assert tasks, "no task selected"

# the longest tasks first: the whole-file validators, then the slices
heavy = [t for t in tasks if t.startswith("optin_fixedpoint_") or t.startswith("optin_checkpoint_")] + ["validate_cublas", "validate_inactive_read", "validate_conv_gather", "validate_cublas_batched", "validate_gather_framed", "validate_coarsen", "validate_split", "validate_jacc_split", "validate_corpus_flags", "validate_corpus", "validate_zerotrip", "validate_conv_contraction",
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
                if rel in ("test/sabotage_run.jl", "test/validate_checkpoint.jl"):
                    text = open(p).read()
                    if rel == "test/sabotage_run.jl":
                        old = "        r = sab_run(script, noff)\n"
                        assert text.count(old) == 1
                        text = text.replace(old, old + '        println("SABV\\t", r.state, "\\t", r.how)\n')
                    else:
                        old = 'occursin(get(ENV, "CKV_SAB", ""), label) || continue'
                        assert text.count(old) == 1
                        text = text.replace(old, 'any(t -> occursin(t, label), split(get(ENV, "CKV_SAB", ""), "|")) || continue')
                    data = text.encode(); ti = tarfile.TarInfo("tree/STADE.jl/" + rel); ti.size = len(data); ti.mode = 0o644
                    t.addfile(ti, io.BytesIO(data))
                    continue
                add_file(p, "tree/STADE.jl/" + rel)
    for f in ("Project.toml", "Manifest.toml"):
        add_file(os.path.join(repo, f), "tree/STADE.jl/" + f)
    base = subprocess.check_output(["git", "-C", repo, "show", o.base + ":src/STADE.jl"])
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
    # the benchmark kit and the ignore file that five and one validators read
    for d in ("kernels", "tools"):
        t.add(os.path.join(repo, "benchmarks", "stade_vs_jax", d), arcname="tree/STADE.jl/benchmarks/stade_vs_jax/" + d,
              filter=lambda i: None if "__pycache__" in i.name or i.name.endswith(("_b.jl", "_d.jl", "_hv.jl", ".yaml")) else i)
    t.add(os.path.join(repo, ".gitignore"), arcname="tree/STADE.jl/.gitignore")
    for k, v in SLICE_ENV.items():
        add_text(f"tree/tasks/slice_{k}.txt", v["val"], 0o644)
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
verdict = Dict{String,Int}(); odd = Any[]; notok = Dict{String,Any}()
tasks = Dict{String,Any}()
failed = Dict{String,Any}()
function cgroup_memory()
    d = Dict{String,String}()
    isfile("/proc/self/cgroup") || return d
    for l in eachline("/proc/self/cgroup")
        parts = split(l, ':'; limit = 3)
        length(parts) == 3 || continue
        base = parts[2] == "" ? "/sys/fs/cgroup" : occursin("memory", parts[2]) ? "/sys/fs/cgroup/memory" : ""
        base == "" && continue
        # the job's own group and the groups above it: the limit and the kill counter may sit on a parent
        rel = String(lstrip(parts[3], '/'))
        while true
            for f in ("memory.events", "memory.peak", "memory.max", "memory.failcnt", "memory.max_usage_in_bytes", "memory.limit_in_bytes", "memory.oom_control")
                p = joinpath(base, rel, f)
                isfile(p) && (d[joinpath(rel, f)] = try replace(strip(read(p, String)), "\n" => " ") catch; "unreadable" end)
            end
            rel == "" && break
            rel = dirname(rel)
        end
    end
    return d
end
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
    susp = [first(l, 200) for l in lines if occursin(r"NOT OK|FAILED|\bFAIL\b|\bERR\b", l)]
    isempty(susp) || (tasks[String(n)]["susp"] = vcat(length(susp), first(susp, 4)))
    isempty(summ) || (tasks[String(n)]["summary"] = summ)
    for (i, l) in enumerate(lines)
        if startswith(l, "SABV\t")
            p = split(l, '\t'); verdict[p[2]] = get(verdict, p[2], 0) + 1
            if p[2] in ("died", "loadfail")
                nxt = findnext(x -> occursin("sabotage", x), lines, i + 1)
                push!(odd, [String(n), String(p[2]), length(p) > 2 ? first(p[3], 200) : "", nxt === nothing ? "" : first(lines[nxt], 200)])
            end
        end
    end
    bad = [first(l, 300) for l in lines if occursin(r"NOT OK|FAIL|below|OVER|threw|^ERROR|NOT CAUGHT|anchor found", l) && !startswith(l, "ok") && !occursin(r"^SABV|^\S+ \[\w+\]\s+ok ", l)]
    notok[String(n)] = bad[1:min(end, 60)]
    nots = [first(l, 250) for l in lines if occursin(r"NOT CAUGHT|NOT OK sabotage|anchor (not found|found \d)", l)]
    isempty(nots) || append!(notok[String(n)], nots)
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
res["cgroup"] = cgroup_memory(); res["mem"] = sh("free -g | head -2 | tail -1")
res["verdict"] = verdict; res["odd"] = odd; res["notok"] = notok
println(JSON3.write(res))
'''.replace("__PAYLOAD__", payload)
if o.script:
    open(o.out, "w").write(driver)
else:
    json.dump({"input": {"_script": driver, "_topology": "cpu_parallel_rome"}}, open(o.out, "w"))
print(o.out, os.path.getsize(o.out), "bytes,", len(tasks), "tasks")
