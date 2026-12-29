# random_run.jl
#
# Runs the random-kernel tester over a range of seeds: julia random_run.jl FIRST LAST [OUTDIR]. STADE_SRC selects another STADE.jl.
# The seeds run in child processes, a batch each, so that the memory of compiled code is bounded and a process that dies is seen: its seed is `died`, never ok.
# OUTDIR/fail_<seed>.jl holds the source, the input and the failures of each failing seed.

rk_root() = dirname(@__DIR__)

# runs in the child: one line before each seed and one after it, so the parent knows which seed a dead process was on
function rk_child(seeds::Vector{Int}, outdir::String)
    for seed in seeds
        println("RK\tstart\t", seed); flush(stdout)
        r = Base.invokelatest(rk_seed, seed)
        for x in r.rows
            println("RK\trow\t", seed, "\t", x.config, "\t", x.result, "\t", x.oracle)
        end
        println("RK\tfeatures\t", join(r.features, ","), "\t", r.status)
        if Base.invokelatest(rk_failed, r)
            write(joinpath(outdir, "fail_$seed.jl"), Base.invokelatest(rk_report, seed, r))
        end
        println("RK\tdone\t", seed, "\t", r.status, "\t", r.detail); flush(stdout)
    end
end

# (rows, statuses, features of the accepted kernels, of them those with a refused configuration, died seeds). `src` is the STADE.jl under test
function rk_campaign(seeds::Vector{Int}, outdir::String; src::String = joinpath(rk_root(), "src", "STADE.jl"), batch::Int = 50, verbose::Bool = false)
    mkpath(outdir)
    rows = NamedTuple[]; statuses = Dict{Int,String}(); features = Dict{String,Int}(); died = Int[]
    refusing = Set{Int}(); refused_features = Dict{String,Int}()
    at = 1      # position in `seeds`
    while at <= length(seeds)
        group = seeds[at:min(at + batch - 1, length(seeds))]
        next = group[1]
        script = "include($(repr(src))); include($(repr(joinpath(@__DIR__, "random_lib.jl")))); include($(repr(@__FILE__))); rk_child($group, $(repr(outdir)))"
        errors = joinpath(outdir, "stderr_$next.txt")
        proc = open(pipeline(`$(Base.julia_cmd()) --startup-file=no -e $script`; stderr = errors))
        running = nothing; last_done = nothing
        for line in eachline(proc)
            p = split(line, '\t')
            (length(p) >= 2 && p[1] == "RK") || continue
            if p[2] == "start"
                running = parse(Int, p[3])
            elseif p[2] == "row"
                push!(rows, (seed = parse(Int, p[3]), config = String(p[4]), result = Symbol(p[5]), oracle = String(p[6])))
                p[5] == "refused" && push!(refusing, parse(Int, p[3]))
            elseif p[2] == "features"
                p[4] == "ok" || continue
                for f in split(p[3], ',')
                    features[String(f)] = get(features, String(f), 0) + 1
                    running in refusing && (refused_features[String(f)] = get(refused_features, String(f), 0) + 1)
                end
            else
                last_done = parse(Int, p[3]); running = nothing
                statuses[last_done] = String(p[4])
                verbose && println("seed ", last_done, " ", p[4])
            end
        end
        wait(proc)
        if success(proc)
            rm(errors; force = true)
            at += length(group)
        else
            # a child that dies before its first seed cannot load: nothing was tested, so stop
            running === nothing && last_done === nothing && error("rk_campaign: the child process does not start:\n" * first(read(errors, String), 2000))
            # a process that dies between two seeds takes the next one with it
            i = running === nothing ? findfirst(==(last_done), group) + 1 : findfirst(==(running), group)
            i = min(i, length(group))
            push!(died, group[i]); statuses[group[i]] = "died"
            at += i
        end
    end
    return (rows = rows, statuses = statuses, features = features, refused_features = refused_features, died = died)
end

# (seed, config, oracle) of every failure
function rk_failures(c)
    out = [(x.seed, x.config, x.oracle) for x in c.rows if x.result in (:wrong, :crash)]
    append!(out, [(s, "-", st) for (s, st) in c.statuses if st in ("parse", "invalid", "died")])
    return sort(out)
end

function rk_summary(c)
    count_of(it) = (d = Dict{Any,Int}(); foreach(x -> d[x] = get(d, x, 0) + 1, it); sort(collect(d); by = string))
    println("kernels by status: ", join(["$k $v" for (k, v) in count_of(values(c.statuses))], ", "))
    println("results: ", join(["$k $v" for (k, v) in count_of((x.config, x.result) for x in c.rows)], ", "))
    println("accepted kernels with each feature: ", join(["$k $v" for (k, v) in sort(collect(c.features))], ", "))
    println("of them with a refused configuration: ", join(["$k $v" for (k, v) in sort(collect(c.refused_features))], ", "))
    println("refusals by reason: ", join(["$k $v" for (k, v) in count_of(x.oracle for x in c.rows if x.result === :refused)], ", "))
    fails = rk_failures(c)
    for f in fails
        println("NOT OK seed ", f[1], "  ", f[2], "  ", f[3])
    end
    println(isempty(fails) ? "all $(length(c.statuses)) seeds passed" : "$(length(unique(first.(fails)))) of $(length(c.statuses)) seeds NOT OK")
    return length(fails)
end

if abspath(PROGRAM_FILE) == @__FILE__
    a = parse(Int, ARGS[1]); b = parse(Int, ARGS[2])
    out = length(ARGS) >= 3 ? abspath(ARGS[3]) : joinpath(@__DIR__, "random-failures")
    c = rk_campaign(collect(a:b), out; src = get(ENV, "STADE_SRC", joinpath(rk_root(), "src", "STADE.jl")))
    exit(rk_summary(c) == 0 ? 0 : 1)
end
