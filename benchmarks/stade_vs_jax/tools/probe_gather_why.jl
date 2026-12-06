# Probe: generate the CUDA adjoint of several kernels with the instrumented STADE copy and write the guard that refuses each loop.
# Usage: julia probe_many.jl STADE_SRC OUTDIR NAME=KERNEL.jl ...
src, outdir = ARGS[1], ARGS[2]
include(src)
using .STADE
mkpath(outdir)
for spec in ARGS[3:end]
    name, kern = String.(split(spec, "="; limit = 2))
    d = joinpath(outdir, name); mkpath(d)
    try
        b = joinpath(d, "adj.jl"); c = joinpath(d, "adj.cuda.jl")
        STADE.stade_adjoint_file(kern, b; keep_push_pop = false, fuse_ii_loops = true, primal_outputs = false)
        empty!(STADE.GATHER_LOG)
        STADE.stade_cuda_file(b, c; fresh_gradient = true, precision = Float32)
        open(joinpath(d, "gather_log.tsv"), "w") do io
            println(io, "var\tlo\thi\trefused_at_line\tbody_stmts")
            for r in STADE.GATHER_LOG; println(io, join(r, "\t")); end
        end
        txt = read(c, String)
        println(name, ": loops tried ", length(STADE.GATHER_LOG), ", rewritten ", count(r -> r[4] == 0, STADE.GATHER_LOG),
                ", atomic text matches ", length(collect(eachmatch(r"CUDA\.@atomic ", txt))), ", __gj_ ", length(collect(eachmatch(r"__gj_", txt))))
    catch e
        println(name, ": ERROR ", sprint(showerror, e)[1:min(end, 300)])
    end
end
