# make_jax_profile_job.jl: build job PJ1, a V100 profile of the JAX gradient and the JAX training step (fm_jax_profile.py) at batch 8192 and width 128.
# The job needs no STADE code. It runs fm_jax_profile.py in the virtualenv $WORK/stade_fw_venv and prints its JSON line.
# Run: julia make_jax_profile_job.jl OUTDIR [NB N_H]    (wrap the job with ../contraction_gate/wrap_clean_ld.py before the submission)
using Base64, JSON3
out = ARGS[1]; mkpath(out)
nb = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 8192
nh = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 128
here(f) = joinpath(@__DIR__, f)
b64(f) = base64encode(read(here(f), String))
script = """
using JSON3, Base64
work = mktempdir()
write(joinpath(work, "fm_jax_train.py"), String(base64decode("$(b64("fm_jax_train.py"))")))
pyfile = joinpath(work, "fm_jax_profile.py"); write(pyfile, String(base64decode("$(b64("fm_jax_profile.py"))")))
venv = get(ENV, "WORK", "") * "/stade_fw_venv/bin/python"
res = Dict{String,Any}()
if isfile(venv)
    try
        cmd = `env -u LD_LIBRARY_PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \$venv \$pyfile $nb $nh`
        o = IOBuffer(); e = IOBuffer()
        run(pipeline(cmd, stdout = o, stderr = e))
        lines = filter(!isempty, split(String(take!(o)), '\\n'))
        println(last(lines))
    catch ex
        println(JSON3.write(Dict("error" => first(sprint(showerror, ex), 800))))
    end
else
    println(JSON3.write(Dict("error" => "no python at " * venv)))
end
"""
open(joinpath(out, "PJ1.json"), "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println("PJ1 ", filesize(joinpath(out, "PJ1.json")), " bytes")
