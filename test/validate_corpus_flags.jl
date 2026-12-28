# Runs validate_corpus over all four (keep_push_pop, fuse_ii_loops) combinations.
#
# Including validate_corpus.jl only defines validate_corpus(). The first call
# uses its defaults (keep_push_pop=false, fuse_ii_loops=true), and the loop
# covers the other three. The exit code is 1 when any check of the four runs fails.
#
# Each run regenerates every _b.jl/_d.jl/_hv.jl and deletes the .yaml baselines
# first, so the runs are independent and order does not matter.
#
#   cd test && julia validate_corpus_flags.jl

println("\n================ keep_push_pop=false  fuse_ii_loops=true ================")
include(joinpath(@__DIR__, "validate_corpus.jl"))
results = validate_corpus(joinpath(@__DIR__, "val-corpus"))

for (kpp, fuse) in ((false, false), (true, false), (true, true))
    println("\n================ keep_push_pop=", kpp, "  fuse_ii_loops=", fuse, " ================")
    append!(results, validate_corpus(joinpath(@__DIR__, "val-corpus"); keep_push_pop = kpp, fuse_ii_loops = fuse))
end

bad = count(r -> r.status != :ok, results)
println("\n", length(results) - bad, "/", length(results), " checks passed in the four runs", bad == 0 ? "" : "   *** $bad NOT OK ***")
bad == 0 || exit(1)
