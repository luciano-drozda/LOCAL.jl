# make_jax_ddp_job.jl: build a multi_gpu_single_node job (2 A30 in one node, one Julia process) that runs the JAX data-parallel reference fm_jax_ddp.py (Part A, step 7 of ../PLAN_scaling_and_enzyme.md).
# JAX sees both GPUs in one process and uses shard_map with jax.lax.psum of the gradients. Phases, one Python process for each case (memory protocol of ../../stade_vs_jax/PROCEDURE.md section 4):
#   check  P = 2 against the sum of two single-device gradients (width check_nh)
#   mem    for each width: weak P = 1 and 2, strong P = 1 and 2, labels J (default autotuning) and Ja0 (XLA_FLAGS=--xla_gpu_autotune_level=0)
#   time   for each width: P = 1 and 2, weak and strong, rotating blocks
# Input fields as in make_ddp_job.jl (phases, widths, nb_local, nb_strong, block, rounds, leak_steps, check_nh, check_nb_local). The job prints one JSON line.
# Run: julia make_jax_ddp_job.jl OUT.json [key=value ...]
using Base64
using JSON3
out = ARGS[1]
kv = Dict{String,Any}()
for a in ARGS[2:end]
    k, v = split(a, "="; limit = 2)
    kv[k] = k == "phases" ? String(v) : (k == "widths" ? parse.(Int, split(v, ",")) : parse(Int, v))
end
here(f) = joinpath(@__DIR__, f)
py_train = base64encode(read(here("fm_jax_train.py"), String)); py_ddp = base64encode(read(here("fm_jax_ddp.py"), String))
script = """
using JSON3, Base64
cfg = JSON3.read(ARGS[1])
getc(k, d) = haskey(cfg, k) ? cfg[k] : d
phases = split(String(getc(:phases, "check,mem,time")), ",")
widths = collect(Int, getc(:widths, [128, 512, 1024]))
nbl = Int(getc(:nb_local, 8192)); nbs = Int(getc(:nb_strong, 32768)); blk = Int(getc(:block, 500)); rounds = Int(getc(:rounds, 10)); leak = Int(getc(:leak_steps, 200))
check_nh = Int(getc(:check_nh, 128)); check_nbl = Int(getc(:check_nb_local, 2048))
res = Dict{String,Any}("topology" => "multi_gpu_single_node", "check" => [], "mem" => [], "time" => [])
work = mktempdir()
write(joinpath(work, "fm_jax_train.py"), String(base64decode("$py_train"))); write(joinpath(work, "fm_jax_ddp.py"), String(base64decode("$py_ddp")))
venv = get(ENV, "WORK", "") * "/stade_fw_venv/bin/python"
function runpy(args...; mode = "weak", flags = "")
    try
        cmd = `env -u LD_LIBRARY_PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 DDP_MODE=\$mode XLA_FLAGS=\$flags \$venv \$(joinpath(work, "fm_jax_ddp.py")) \$(string.(args))`
        o = IOBuffer(); e = IOBuffer()
        run(pipeline(cmd, stdout = o, stderr = e))
        lines = filter(!isempty, split(String(take!(o)), '\\n'))
        return JSON3.read(last(lines))
    catch ex
        return Dict("error" => first(sprint(showerror, ex), 600), "args" => [string(a) for a in args], "mode" => mode)
    end
end
if !isfile(venv)
    res["jax_error"] = "no python at " * venv
else
    "check" in phases && push!(res["check"], runpy("check", check_nh, check_nbl, nbs, 2))
    if "mem" in phases
        for n_h in widths, (mode, P) in (("weak", 1), ("weak", 2), ("strong", 1), ("strong", 2)), (label, flags) in (("J", ""), ("Ja0", "--xla_gpu_autotune_level=0"))
            r = runpy("mem", n_h, nbl, nbs, P, 10, 2, leak; mode = mode, flags = flags)
            push!(res["mem"], Dict("label" => label, "result" => r))
        end
    end
    if "time" in phases
        for n_h in widths
            push!(res["time"], runpy("time", n_h, nbl, nbs, 2, blk, rounds))
        end
    end
end
println(JSON3.write(res))
"""
open(out, "w") do io; JSON3.write(io, Dict("input" => merge(Dict{String,Any}("_script" => script, "_topology" => "multi_gpu_single_node"), kv))); end
println(out, " ", filesize(out), " bytes")
