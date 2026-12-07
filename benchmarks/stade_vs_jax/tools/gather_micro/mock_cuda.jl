# CPU mock of the parts of CUDA.jl and JSON3 that gather_micro.jl uses. It runs the threads one after the other. For a test of the script only.
module CUDA
export blockIdx, blockDim, threadIdx, @cuda, CuArray
const ST = Ref((Int32(1), Int32(1), Int32(1), Int32(1)))   # block x, block y, threads per block, thread x
blockIdx() = (x = ST[][1], y = ST[][2]); blockDim() = (x = ST[][3],); threadIdx() = (x = ST[][4],)
const CuArray = Array
allowscalar(::Bool) = nothing
synchronize() = nothing
device() = :mock; name(_) = "CPU mock"; driver_version() = v"0"; runtime_version() = v"0"
unsafe_free!(_) = nothing
macro atomic(ex); esc(ex); end
macro elapsed(ex); :(Base.@elapsed $(esc(ex))); end
macro cuda(args...)
    call = args[end]; th = nothing; bl = nothing
    for o in args[1:end-1]; o.args[1] == :threads ? (th = o.args[2]) : (bl = o.args[2]); end
    f = call.args[1]; as = call.args[2:end]
    quote
        local T = $(esc(th)); local B = $(esc(bl))
        local BX, BY = B isa Tuple ? B : (B, 1)
        for by in 1:BY, bx in 1:BX, t in 1:T
            $(@__MODULE__).ST[] = (Int32(bx), Int32(by), Int32(T), Int32(t))
            $(esc(f))($(map(esc, as)...))
        end
    end
end
end
module JSON3
tojson(x::AbstractDict) = "{" * join(("\"$k\":" * tojson(v) for (k, v) in x), ",") * "}"
tojson(x::AbstractVector) = "[" * join(tojson.(x), ",") * "]"
tojson(x::AbstractString) = "\"$x\""; tojson(x::Bool) = string(x); tojson(x::Number) = string(x)
write(x) = tojson(x)
end
