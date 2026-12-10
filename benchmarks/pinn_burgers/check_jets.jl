# Check of the hand-written jets of burgers_pinn.jl against finite differences of an independent network.
# Run: julia check_jets.jl [kernel.jl]    (the optional argument is a changed kernel, for the sabotage test)
using Random, LinearAlgebra
include(length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "burgers_pinn.jl"))
Random.seed!(7)
W = 6; nc = 5; nb = 4; nu = 0.01 / pi
wx1 = randn(W); wt1 = randn(W); b1 = randn(W) * 0.3
w2 = randn(W * W) / sqrt(W); b2 = randn(W) * 0.3
w3 = randn(W * W) / sqrt(W); b3 = randn(W) * 0.3
w4 = randn(W); b4 = randn(1)
# the reference network: matrices, written apart from the kernel
function unet(x, t)
    a1 = tanh.(wx1 .* x .+ wt1 .* t .+ b1)
    a2 = tanh.(reshape(w2, W, W)' * a1 .+ b2)
    a3 = tanh.(reshape(w3, W, W)' * a2 .+ b3)
    return dot(w4, a3) + b4[1]
end
xc = 2 .* rand(nc) .- 1; tc = rand(nc); xb = 2 .* rand(nb) .- 1; tb = rand(nb); uref = randn(nb)
h = 1e-4
function rref(x, t)
    u = unet(x, t)
    ux = (unet(x + h, t) - unet(x - h, t)) / (2h)
    ut = (unet(x, t + h) - unet(x, t - h)) / (2h)
    uxx = (unet(x + h, t) - 2u + unet(x - h, t)) / h^2
    return ut + u * ux - nu * uxx
end
loss_ref = sum(rref(xc[i], tc[i])^2 for i in 1:nc) + sum((unet(xb[i], tb[i]) - uref[i])^2 for i in 1:nb)
sc(n) = zeros(n)
loss = zeros(1)
burgers_pinn(loss, xc, tc, xb, tb, uref, wx1, wt1, b1, w2, b2, w3, b3, w4, b4, nu, 1.0, 1.0,
             sc(nc * W), sc(nc * W), sc(nc * W), sc(nc * W), sc(nc * W), sc(nc * W), sc(nc * W), sc(nc * W),
             sc(nc * W), sc(nc * W), sc(nc * W), sc(nc * W), sc(nb * W), sc(nb * W), sc(nb * W), W, nc, nb)
rel = abs(loss[1] - loss_ref) / abs(loss_ref)
println("kernel loss ", loss[1], "  reference loss ", loss_ref, "  relative difference ", rel)
println(rel < 1e-6 ? "PASS: jets agree with finite differences" : "FAIL: jets differ")
exit(rel < 1e-6 ? 0 : 1)
