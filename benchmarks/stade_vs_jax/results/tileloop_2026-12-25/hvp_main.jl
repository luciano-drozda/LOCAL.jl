# Adjoint and HVP device parity for three kit kernels, at the default block cap and with one block (the tile loop then makes several passes)
include(joinpath(ROOT, "test", "validate_corpus_gpu.jl"))
include(joinpath(ROOT, "inputs.jl"))
jstr(s) = "\"" * replace(string(s), "\\" => "\\\\", "\"" => "\\\"", "\n" => " ") * "\""
rows = String[]
function one_case(name, size, cap, mode)
    path = joinpath(ROOT, "kernels", name * ".jl")
    expr = STADE.io_read_corpus_entry(path)
    kernel = STADE.parse_kernel(expr)
    inp = Base.invokelatest(bench_inputs, name, size)
    int_args = Dict{Symbol,Int}(k => v for (k, v) in inp if v isa Integer)
    values = Dict{Symbol,Any}(k => v for (k, v) in inp if !(v isa Integer))
    Random.seed!(7)
    seeds = [STADE.val_random_values_like(kernel, values) for _ in 1:2]
    tan = [STADE.val_random_values_like(kernel, values) for _ in 1:2]
    shtan = [STADE.val_random_values_like(kernel, values) for _ in 1:2]
    ENV["STADE_PRIVATE_BLOCKS"] = string(cap)
    out = mode == :hvp ? STADE.stade_hvp(expr; keep_push_pop = false) : STADE.stade_adjoint(expr; keep_push_pop = false)
    be = STADE.cgen_backend_cuda()
    plan_init = STADE.stade_gpu(out.initstacks, be)
    plan_gen = STADE.stade_gpu(mode == :hvp ? out.hvp : out.adjoint, be; init_hosts = Dict{Symbol,Expr}(plan_init.host.args[1].args[1] => plan_init.host))
    plan_init = merge(plan_init, (host = STADE.cgen_shrink_stacks(plan_init.host, plan_gen.dead_stacks, plan_gen.compact_stacks),))
    tiled = count(k -> occursin("__pstride", string(k)), plan_gen.kernels)
    names = Symbol[a for a in out.initstacks.args[1].args[2:end]]
    st = Base.invokelatest(gval_check_backend, kernel, int_args, values, seeds, out, plan_init, plan_gen, names, CuArray, Array, be.atomic_macro;
                           mode, tan_seeds = mode == :hvp ? tan : Any[], shtan_seeds = mode == :hvp ? shtan : Any[])
    dev_init = Core.eval(Main, plan_init.host.args[1].args[1])
    stacks = gval_live_init_stacks(dev_init, gval_stack_extra(names, int_args, values, CuArray))
    mb = sum(Float64[sizeof(s) for s in stacks if s isa AbstractArray]; init = 0.0) / 1e6
    return "{\"kernel\":$(jstr(name)),\"size\":$(jstr(size)),\"cap\":$cap,\"mode\":$(jstr(mode)),\"ok\":$(st.ok),\"max_rel_err\":$(st.max_rel_err),\"rtol\":$(st.rtol),\"elements_changed\":$(st.elements_changed),\"tiled_kernels\":$tiled,\"stack_mb\":$mb}"
end
for name in ["conv3x3", "unet2", "mpnn_gather"], size in ["tiny", "small"], cap in [5120, 1], mode in [:adjoint, :hvp]
    r = try
        Base.invokelatest(one_case, name, size, cap, mode)
    catch e
        "{\"kernel\":$(jstr(name)),\"size\":$(jstr(size)),\"cap\":$cap,\"mode\":$(jstr(mode)),\"ok\":false,\"error\":$(jstr(first(sprint(showerror, e), 600)))}"
    end
    push!(rows, r); println(stderr, r); flush(stderr)
end
delete!(ENV, "STADE_PRIVATE_BLOCKS")
res = validate_corpus_gpu(joinpath(ROOT, "corpus"); run_jacc = false, write_generated = false)
crows = ["{\"kernel\":$(jstr(r.kernel)),\"mode\":$(jstr(r.mode)),\"status\":$(jstr(r.status)),\"elements_changed\":$(r.elements_changed)}" for r in res]
println("{\"device\":$(jstr(CUDA.name(CUDA.device()))),\"rows\":[", join(rows, ","), "],\"corpus\":[", join(crows, ","), "]}")
