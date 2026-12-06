include(joinpath(@__DIR__, "core.jl"))
using Random
# Local test of the logic in Float64: gather form against scatter reference, frame cells of ub non-zero
Random.seed!(1)
bad = 0
for n in (1, 2, 3, 5, 13, 64)
    ld = n + 2; N = ld * ld; hh = 0.37
    fb = rand(N); tb = rand(N); ub = rand(N)
    fb1, tb1, ub1 = copy(fb), copy(tb), copy(ub)
    fb2, tb2, ub2 = copy(fb), copy(tb), copy(ub)
    ref_scatter!(fb1, tb1, ub1, hh, ld, n)
    cpu_gather!(fb2, tb2, ub2, hh, ld, n)
    e = (maximum(abs.(fb1 .- fb2)), maximum(abs.(tb1 .- tb2)), maximum(abs.(ub1 .- ub2)))
    println("n=$n  max abs diff fb, tb, ub = ", e)
    all(x -> x < 1e-13, e) || (global bad += 1)
end
# sabotage: a gather without the interior test of the neighbours must fail
n = 13; ld = n + 2; N = ld * ld
ub = rand(N); tb = zeros(N); fb = zeros(N)
tb1 = zeros(N); fb1 = zeros(N); ub1 = copy(ub); ref_scatter!(fb1, tb1, ub1, 0.5, ld, n)
tbs = zeros(N)
for q in 1:N
    s = ub[q]; (q > 1) && (s += ub[q - 1]); (q < N) && (s += ub[q + 1]); (q > ld) && (s += ub[q - ld]); (q + ld <= N) && (s += ub[q + ld])
    tbs[q] += 0.2 * s
end
println("sabotage (no interior test) max abs diff of tb = ", maximum(abs.(tb1 .- tbs)), "  (must be large)")
# chain: fused gather form against the scatter chain, interior of Y zero at the start; the array read by the last step is zeroed at the end
for n in (1, 2, 5, 13, 40), K in (1, 2, 5, 6)
    ld = n + 2; N = ld * ld; hh = 0.37
    fb = rand(N); X = rand(N); Y = rand(N)
    for j in 1:n, i in 1:n; Y[j * ld + i + 1] = 0.0; end
    fb1, X1, Y1 = copy(fb), copy(X), copy(Y); fb2, X2, Y2 = copy(fb), copy(X), copy(Y)
    ref_chain!(fb1, X1, Y1, hh, ld, n, K)
    cpu_chain_fused!(fb2, X2, Y2, hh, ld, n, K)
    last_in = isodd(K) ? X2 : Y2
    for q in 1:N; gzero!(last_in, ld, n, q); end
    e = (maximum(abs.(fb1 .- fb2)), maximum(abs.(X1 .- X2)), maximum(abs.(Y1 .- Y2)))
    all(x -> x < 1e-12, e) || (global bad += 1; println("chain n=$n K=$K FAILED ", e))
end
println(bad == 0 ? "LOGIC OK" : "LOGIC FAILED")
