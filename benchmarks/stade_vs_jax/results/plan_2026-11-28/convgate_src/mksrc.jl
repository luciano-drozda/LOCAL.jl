include("/home/claude/local.jl/test/validate_conv_gather.jl")
open("sources.jl", "w") do io
    println(io, "const SRC = Dict{String,String}(")
    for (k, v) in (("cvk", CONV_SRC), ("cvs", SKIP_SRC), ("cgw", CG_W2), ("cgx", CG_W3), ("cg5", CG_K5), ("cv7", CG_S7), ("cgs", CG_ST))
        println(io, "    ", repr(k), " => ", repr(v), ",")
    end
    println(io, ")")
end
println("ok")
