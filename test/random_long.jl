# random_long.jl
#
# The long run of the random-kernel tester on new seeds: julia random_long.jl FIRST LAST [OUTDIR] [JOBS]. STADE_SRC selects another STADE.jl.
# Blocks of seeds run through rk_campaign (random_run.jl), JOBS child processes at a time. OUTDIR/report.md holds the totals and, for each group of
# failing seeds with the same failures, the shortest failing kernel. OUTDIR/fail_<seed>.jl holds each failing seed. The exit code is 1 on a failure.
# Run it on a many-core node. The suite does not run it: validate_random_kernels.jl checks the fixed seeds.
isdefined(Main, :rk_campaign) || include(joinpath(@__DIR__, "random_run.jl"))

# a child takes about 1.2 GB at its largest, so the memory of the node limits the number of children before the cores do
function rk_jobs()
    slurm(name) = parse(Int, get(ENV, name, "0"))
    # Slurm states the limit of a job in MB, for each node or for each CPU
    mb = slurm("SLURM_MEM_PER_NODE") > 0 ? slurm("SLURM_MEM_PER_NODE") : slurm("SLURM_MEM_PER_CPU") * slurm("SLURM_CPUS_ON_NODE")
    mem = mb > 0 ? mb * 2^20 : Int(Sys.total_memory())
    return clamp(floor(Int, mem / (1.4 * 2^30)), 1, Sys.CPU_THREADS)
end

# the source of a failing seed, without its inputs and results
rk_source(path) = String(first(split(read(path, String), "\n# ints")))

# (failures, seeds) of each group of seeds with the same failures, the largest group first
function rk_groups(fails)
    of = Dict{Int,Vector{String}}()
    foreach(f -> push!(get!(of, f[1], String[]), "$(f[2]): $(f[3])"), fails)
    groups = Dict{Vector{String},Vector{Int}}()
    foreach(s -> push!(get!(groups, sort(of[s]), Int[]), s), sort!(collect(keys(of))))
    return sort(collect(groups); by = g -> (-length(g[2]), first(g[2])))
end

function rk_long_report(io::IO, first_seed, last_seed, src, outdir, parts, problems; shown::Int = 12)
    rows = vcat((p.rows for p in parts)...); statuses = merge(Dict{Int,String}(), (p.statuses for p in parts)...)
    total(key) = mergewith(+, Dict{String,Int}(), (getproperty(p, key) for p in parts)...)
    features = total(:features); refused = total(:refused_features)
    count_of(it) = (d = Dict{Any,Int}(); foreach(x -> d[x] = get(d, x, 0) + 1, it); sort!(collect(d); by = string))
    fails = sort(vcat((rk_failures(p) for p in parts)...))
    println(io, "# Random-kernel long run\n")
    println(io, "- Seeds: ", first_seed, " to ", last_seed, " (", length(statuses), " run)")
    println(io, "- Julia ", VERSION, ", STADE file `", src, "`")
    println(io, "- Kernels by status: ", join(["$k $v" for (k, v) in count_of(values(statuses))], ", "))
    println(io, "- Seeds with a failure: ", length(unique(first.(fails))))
    println(io, "- Blocks that did not run: ", length(problems))
    foreach(p -> println(io, "    - ", p), problems)
    println(io, "\n## Results by configuration\n\n| Configuration | ok | refused | shared_primal | wrong | crash |\n|---|---|---|---|---|---|")
    by = Dict(count_of((x.config, x.result) for x in rows))
    for c in sort!(unique(x.config for x in rows))
        println(io, "| ", c, " | ", join([get(by, (c, r), 0) for r in (:ok, :refused, :shared_primal, :wrong, :crash)], " | "), " |")
    end
    println(io, "\n## Refusals by feature\n\n| Feature | Accepted kernels | With a refused configuration |\n|---|---|---|")
    for f in sort!(collect(keys(features)))
        println(io, "| ", f, " | ", features[f], " | ", round(Int, 100 * get(refused, f, 0) / features[f]), " % |")
    end
    println(io, "\n## Failures")
    isempty(fails) && return println(io, "\nNone.")
    groups = rk_groups(fails)
    println(io, "\n", length(groups), " groups of seeds with the same failures. The first ", min(shown, length(groups)), " follow, each with its shortest kernel.")
    for (what, seeds) in first(groups, shown)
        println(io, "\n### ", length(seeds), " seeds: ", join(what, ", "), "\n")
        # a seed whose process died has no file
        sources = [rk_source(joinpath(outdir, "fail_$s.jl")) for s in seeds if isfile(joinpath(outdir, "fail_$s.jl"))]
        isempty(sources) ? println(io, "Seeds ", join(first(seeds, 10), ", "), ". No kernel was written.") :
                           println(io, "```julia\n", sources[argmin(length.(sources))], "\n```")
    end
end

# runs the seeds and writes outdir/report.md. Returns the number of failures plus the number of blocks that did not run
function rk_long(first_seed::Int, last_seed::Int, outdir::String; src::String = joinpath(rk_root(), "src", "STADE.jl"), jobs::Int = rk_jobs(), block::Int = 50)
    mkpath(outdir)
    gate = Base.Semaphore(jobs)
    parts = Any[]; problems = String[]
    @sync for a in first_seed:block:last_seed
        @async Base.acquire(gate) do
            b = min(a + block - 1, last_seed)
            try
                push!(parts, rk_campaign(collect(a:b), outdir; src = src, batch = block))
            catch e
                push!(problems, "seeds $a to $b: " * first(first(split(sprint(showerror, e), "\n")), 200))
            end
        end
    end
    isempty(parts) && error("rk_long: no block ran: " * first(problems))
    sort!(problems)
    fails = sort(vcat((rk_failures(p) for p in parts)...))
    open(io -> rk_long_report(io, first_seed, last_seed, src, outdir, parts, problems), joinpath(outdir, "report.md"), "w")
    return length(fails) + length(problems)
end

if abspath(PROGRAM_FILE) == @__FILE__
    a = parse(Int, ARGS[1]); b = parse(Int, ARGS[2])
    out = length(ARGS) >= 3 ? abspath(ARGS[3]) : joinpath(@__DIR__, "random-failures")
    jobs = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : rk_jobs()
    bad = rk_long(a, b, out; src = get(ENV, "STADE_SRC", joinpath(rk_root(), "src", "STADE.jl")), jobs = jobs)
    println(read(joinpath(out, "report.md"), String))
    exit(bad == 0 ? 0 : 1)
end
