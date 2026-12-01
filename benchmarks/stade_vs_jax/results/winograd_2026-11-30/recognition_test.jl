include("/home/claude/local.jl/src/STADE.jl")
be = STADE.cgen_backend_cuda()
file = "st3c.jl"
for prec in (Float64, Float32), (cfg, po, fg) in (("C", true, false), ("A", false, true))
    g = STADE.stade_adjoint(Meta.parse(read(file, String)); keep_push_pop = false, fuse_ii_loops = true, primal_outputs = po)
    pi_ = STADE.stade_gpu(g.initstacks, be; precision = prec)
    for (lbl, cub, bat) in (("default", 67108864, false), ("cublas=1", 1, false), ("cublas=1 batched", 1, true))
        pg = STADE.stade_gpu(g.adjoint, be; precision = prec, fresh_gradient = fg, cublas = cub, cublas_batched = bat, init_hosts = Dict{Symbol,Expr}(pi_.host.args[1].args[1] => pi_.host))
        txt = join(string.(vcat(pg.kernels, [pg.host])), "\n")
        println("$prec $cfg $lbl: kernels ", length(pg.kernels), ", gemm! ", count("gemm!", txt), ", StridedBatched ", count("StridedBatched", txt), ", Dgemm... ", count("cublasDgemmStridedBatched", txt), ", Sgemm... ", count("cublasSgemmStridedBatched", txt), ", __ct_ ", count("__ct_", txt))
    end
end
