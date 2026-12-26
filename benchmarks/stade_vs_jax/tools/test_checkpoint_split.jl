# Check C9 of the checkpoint study: which cell loops of the STADE adjoint does the GPU stage run as kernels?
# burgers2d_multi_inline must have every cell loop as a kernel, without and with checkpoints. burgers2d_multi (local floats) is the control:
# the check must see host loops there, or it cannot see a host loop at all.
#   julia test_checkpoint_split.jl
haskey(ENV, "STADE_SRC") || error("set STADE_SRC to the path of STADE.jl/src/STADE.jl")
include(joinpath(@__DIR__, "check_kernel.jl"))
using Logging

# the verdicts of the loops over the cells (upper or lower bound n * n)
function cell_verdicts(name; kw...)
    pe = STADE.io_read_corpus_entry(bench_kernel_path(name))
    r = with_logger(() -> STADE.stade_adjoint(pe; keep_push_pop = false, kw...), NullLogger())
    plan = STADE.cgen_emit(STADE.cgen_ingest(r.adjoint), STADE.cgen_backend_cuda())
    cells = [d.verdict for d in plan.decisions if :(n * n) in (d.lo, d.hi)]
    return count(!=(:host), cells), count(==(:host), cells)
end

function main()
    bad = 0
    for (lab, kw) in (("plain", (;)), ("checkpoint", (; checkpoint = true)))
        gpu, host = cell_verdicts("burgers2d_multi_inline"; kw...)
        ok = gpu >= 4 && host == 0
        bad += !ok
        println(ok ? "PASS" : "FAIL", " C9 inline ", lab, ": ", gpu, " cell loops are kernels, ", host, " run on the host")
    end
    gpu, host = cell_verdicts("burgers2d_multi")
    ok = host > 0
    bad += !ok
    println(ok ? "PASS" : "FAIL", " C9 control (local floats, plain): ", gpu, " kernels, ", host, " host loops")
    exit(bad == 0 ? 0 : 1)
end
main()
