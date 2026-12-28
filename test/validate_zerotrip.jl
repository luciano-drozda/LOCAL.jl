include(joinpath(@__DIR__, "validate_corpus.jl"))

"""
    validate_zerotrip(dir="val-corpus")

Run the corpus with integer arguments drawn from a range that INCLUDES zero, so
loops whose bound is an integer argument actually execute zero times.

Why this exists. Six separate analyses in STADE.jl have treated a loop that may
not run as having run -- `norm_first_touch`, `cgen_last_assign_is_zero`,
`ii_kill_and_collect!`, `cgen_loop_convergent_constant`, and the post-loop
`known_consts` update in both `cgen_body` and `jgen_body`. Every one produced
silently wrong gradients. Not one was reachable from the corpus, because the
baseline generator drew integer arguments from [3, 5] and so no loop ever had a
zero trip count. Each was found only after a kernel was hand-written to retire a
bound past zero (`retire_empty`, `entry_empty`, `ii_kill`), and two of them
needed a GPU run on top of that.

This closes the gap from the other side: instead of relying on someone thinking
to write the kernel, draw the bound. A kernel that degenerates to running nothing
at all is redrawn rather than reported -- `val_generate_baseline` now rejects a
candidate whose observed primal output is identically zero, which is the case the
generator's old comment (wrongly) assumed was the only thing a zero draw could
produce.

Deterministic: validate_corpus seeds per kernel from its name, so a given kernel
draws the same integers on every run.

Expect FEWER kernels than the ordinary corpus run. A kernel whose arrays are
sized from the same integers may have no coherent draw containing a zero, and is
skipped rather than failed -- that is a gap in coverage, not a defect. What
matters is the kernels that DO get a zero-trip draw and still agree with finite
differences.

    cd test && julia validate_zerotrip.jl
"""
# These six kernels write nothing when every integer argument is 0, 1 or 2 (a loop `2:n - 1`, a branch on `n > 2`). The baseline generator rejects each
# draw that carries no signal, so it fails after 256 attempts: 6 kernels x 3 modes = 18 checks that report an error. That is a gap in coverage, not a defect.
zerotrip_gap_kernels() = ["gat_accum_out", "gat_const_idx", "gat_inplace_seq", "if_in_outer_loop", "if_top_two", "stencil_loss"]

# The checks that are not ok and are not part of the known gap.
zerotrip_unexpected(results, gap) = [r for r in results if r.status != :ok && !(r.kernel in gap)]

function validate_zerotrip(dir::String = joinpath(@__DIR__, "val-corpus");
                            keep_push_pop::Bool = false, fuse_ii_loops::Bool = true)
    println("corpus with int args drawn from [0, 2] -- loops whose bound is an int arg can be empty\n")
    results = validate_corpus(dir; keep_push_pop = keep_push_pop, fuse_ii_loops = fuse_ii_loops,
                               int_lo = 0, int_hi = 2)

    # which kernels actually got a zero, i.e. where this run bought coverage the
    # ordinary one cannot
    zero_drawn = String[]
    for f in sort(filter(f -> endswith(f, ".yaml"), readdir(dir)))
        name = splitext(f)[1]
        b = try
            STADE.io_read_baseline_yaml(joinpath(dir, f))
        catch
            continue
        end
        any(v -> v == 0, values(b.int_args)) && push!(zero_drawn, name)
    end

    # a check of the helper itself: a failure outside the gap counts, a failure inside it does not
    fake = [(kernel = "stencil_loss", mode = :adjoint, status = :error, max_rel_err = NaN), (kernel = "advection", mode = :adjoint, status = :ok, max_rel_err = 0.0),
            (kernel = "advection", mode = :hvp, status = :error, max_rel_err = NaN)]
    @assert length(zerotrip_unexpected(fake, zerotrip_gap_kernels())) == 1 && zerotrip_unexpected(fake, zerotrip_gap_kernels())[1].mode == :hvp
    gapn = count(r -> r.status != :ok && r.kernel in zerotrip_gap_kernels(), results)
    for r in zerotrip_unexpected(results, zerotrip_gap_kernels())
        println("NOT OK (outside the known gap): ", r.kernel, " [", r.mode, "] ", r.status)
    end
    bad = length(zerotrip_unexpected(results, zerotrip_gap_kernels()))
    println("\n", length(zero_drawn), " kernels drew a zero-trip bound: ", join(zero_drawn, ", "))
    # These baselines hold integers from [0, 2] and `.yaml` is gitignored, so leaving
    # them behind hands the next script a corpus where nearly every loop is empty.
    # A GPU parity run inheriting one executes no device code and still reports a
    # pass. Deleting them keeps this script's deliberately degenerate draw local to
    # this script.
    for f in filter(f -> endswith(f, ".yaml"), readdir(dir))
        rm(joinpath(dir, f))
    end
    println(length(results) - bad - gapn, "/", length(results), " checks passed", gapn == 0 ? "" : ", $gapn in the known gap (kernels without a signal for integers up to 2)",
            bad == 0 ? "" : "   *** $bad NOT OK ***")
    return bad
end

validate_zerotrip() == 0 || exit(1)
