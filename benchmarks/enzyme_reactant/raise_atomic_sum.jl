# raise_atomic_sum.jl: a sum of squares into a one-element array with CUDA.@atomic, raised by Reactant (CPU backend). Run: julia --project=ENV raise_atomic_sum.jl
using Reactant, CUDA, Enzyme
Reactant.set_default_backend("cpu")
kern!(nrm, r, n) = (i = (blockIdx().x - 1) * 256 + threadIdx().x; i <= n && (CUDA.@atomic nrm[1] += r[i] * r[i]); nothing)
kern_bd!(nrm, r, n) = (i = (blockIdx().x - 1) * blockDim().x + threadIdx().x; i <= n && (CUDA.@atomic nrm[1] += r[i] * r[i]); nothing)
run!(k, nrm, r) = (@cuda threads = 256 blocks = cld(length(r), 256) k(nrm, r, length(r)); nothing)
for (name, k) in (("literal block size", kern!), ("blockDim().x", kern_bd!)), n in (100, 256, 1000, 65025), start in (0.0, 5.0)
    r = collect(1.0:n) ./ n
    nrm = Reactant.to_rarray([start]); xr = Reactant.to_rarray(r)
    try
        Reactant.@jit raise = true raise_first = true run!(k, nrm, xr)
        println("RESULT ", name, " n=", n, " start=", start, " raised=", Array(nrm)[1], " expected=", start + sum(abs2, r))
    catch e
        println("RESULT ", name, " n=", n, " FAILED ", split(sprint(showerror, e), '\n')[1])
    end
    flush(stdout)
end
