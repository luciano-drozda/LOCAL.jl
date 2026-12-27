# Check C9 of the checkpoint study: which cell loops of the STADE adjoint does the GPU stage run as kernels?
# Both forms of the kernel (with local floats and inline) must have every cell loop as a kernel, without and with checkpoints (STADE 0.12.0 or later).
# The control kernel carries a float from one cell to the next: the check must see host loops there, or it cannot see a host loop at all.
#   julia test_checkpoint_split.jl
haskey(ENV, "STADE_SRC") || error("set STADE_SRC to the path of STADE.jl/src/STADE.jl")
include(joinpath(@__DIR__, "check_kernel.jl"))
using Logging

# the verdicts of the loops over the cells (upper or lower bound n * n)
function cell_verdicts(pe; kw...)
    r = with_logger(() -> STADE.stade_adjoint(pe; keep_push_pop = false, kw...), NullLogger())
    plan = STADE.cgen_emit(STADE.cgen_ingest(r.adjoint), STADE.cgen_backend_cuda())
    cells = [d.verdict for d in plan.decisions if :(n * n) in (d.lo, d.hi)]
    return count(!=(:host), cells), count(==(:host), cells)
end

# a running product over the cells: each iteration needs the value of the previous one, so its adjoint loop stays on the host
control_kernel() = :(function carried(u, v, n)
    q = 1.5
    for idx = 1:n * n
        q = q * u[idx]
        v[idx] = q * q
    end
    return nothing
end)

function main()
    bad = 0
    for name in ("burgers2d_multi_inline", "burgers2d_multi"), (lab, kw) in (("plain", (;)), ("checkpoint", (; checkpoint = true)))
        gpu, host = cell_verdicts(STADE.io_read_corpus_entry(bench_kernel_path(name)); kw...)
        ok = gpu >= 4 && host == 0
        bad += !ok
        println(ok ? "PASS" : "FAIL", " C9 ", name, " ", lab, ": ", gpu, " cell loops are kernels, ", host, " run on the host")
    end
    gpu, host = cell_verdicts(control_kernel())
    ok = host > 0
    bad += !ok
    println(ok ? "PASS" : "FAIL", " C9 control (a float carried between cells): ", gpu, " kernels, ", host, " host loops")
    exit(bad == 0 ? 0 : 1)
end
main()
