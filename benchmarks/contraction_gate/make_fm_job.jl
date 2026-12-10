# Builds one V100 payload for the flow-matching adjoint at a given size: parity against the CPU adjoint, time of the loss and of the adjoint.
# The test script is the one of PF6 (benchmarks/flow_matching/make_jobs.jl) with the size replaced. The generated CUDA code follows the environment of this run
# (STADE_TILE_GATE=0 gives the route of v0.9.x). Wrap the payload with wrap_clean_ld.py to avoid the system cuBLAS of the job library path (results/PF21.json).
#   STADE_TILE_GATE=1 julia make_fm_job.jl OUT.json NB NH
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out, nb, nh = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3])
fm = joinpath(@__DIR__, "..", "flow_matching")
tmp = mktempdir()
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(joinpath(fm, "fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
adj_text = read(adj, String)
cu = joinpath(tmp, "fm_loss_b_cuda.jl"); STADE.stade_cuda_file(adj, cu)
adj_cuda = read(cu, String)
wrap(modname, text) = "module $modname\n" * text * "\nend\n"
src = read(joinpath(fm, "make_jobs.jl"), String)
i = findfirst("pf6 = wrap(\"GB\", adj_cuda) * wrap(\"CB\", adj_text) * \"\"\"\n", src)
j = findnext("\n\"\"\"\npayload(\"PF6\"", src, last(i))
body = src[last(i) + 1:first(j) - 1]
body = replace(body, "nb = 65536; n_h = 128; n_f = 8" => "nb = $nb; n_h = $nh; n_f = 8")
script = wrap("GB", adj_cuda) * wrap("CB", adj_text) * replace(body, "\\\$" => "\$")
open(out, "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println(out, " ", filesize(out), " bytes, nb = $nb, n_h = $nh, rule ", get(ENV, "STADE_TILE_GATE", "(default)"))
