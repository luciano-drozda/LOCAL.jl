# The driver of the GPU random-kernel job (gpu_job.py fills the @...@ fields). It unpacks the tree, runs gpu_child.jl in child processes and prints ONE
# JSON line. A child that dies loses one seed: the next child starts after it. A child that writes nothing for 15 minutes is killed. CUDA loads once
# before the first child, without that limit: a first load can take longer (package precompilation), and the limit would kill it.
using Base64
work = get(ENV, "WORK", "/tmp"); isdir(work) || (work = "/tmp")
root = mktempdir(work)
write(joinpath(root, "p.tgz"), base64decode("@PAYLOAD@"))
run(`tar -xzf $(joinpath(root, "p.tgz")) -C $root`)
const LIST = "@LIST@"          # "" for the seed range
const CONTROL = @CONTROL@      # whether the job carries an old STADE.jl to compare with
start = time(); deadline = start + @BUDGET@
child(stade, mode, a, b, out) = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $(joinpath(root, "gpu_child.jl")) $root $(joinpath(root, stade)) $mode $a $b $deadline $out`
children = String[]
function watched(cmd, out, log)
    t = time()
    p = run(pipeline(ignorestatus(cmd); stdout = log, stderr = log, append = true); wait = false)
    last_size, last_change = -1, time()
    while process_running(p)
        sleep(5)
        s = isfile(out) ? filesize(out) : 0
        s != last_size && ((last_size, last_change) = (s, time()))
        time() - last_change > 900 && kill(p, Base.SIGKILL)
    end
    wait(p)
    push!(children, "exit $(p.exitcode) signal $(p.termsignal) seconds $(round(Int, time() - t)) started $(round(Int, t - start)) lines $(length(isfile(out) ? readlines(out) : String[]))")
    return (p.exitcode, p.termsignal)
end
lines(out) = isfile(out) ? readlines(out) : String[]
done_of(out) = [l[6:end] for l in lines(out) if startswith(l, "DONE ")]
log = joinpath(root, "log.txt")
died = String[]
if get(ENV, "RK_DRY", "") != "1"
    p = run(pipeline(ignorestatus(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e "using CUDA; CUDA.zeros(Float64, 1)"`); stdout = log, stderr = log, append = true))
    success(p) || push!(died, "the warm-up (using CUDA) ended with exit code and signal $((p.exitcode, p.termsignal))")
end
warmup = round(Int, time() - start)
# one child outside the seed lanes: its results, and a note when it does not end well
function single(stade, mode, a, name)
    out = joinpath(root, name * ".txt")
    code = watched(child(stade, mode, a, "-", out), out, log)
    code == (0, 0) || push!(died, "the $name child ended with exit code and signal $code")
    return done_of(out)
end
control = !CONTROL ? String[] : isempty(LIST) ? single("old/STADE.jl", "corpus", "@FILTER@", "control") : single("old/STADE.jl", "list", LIST, "control")
corpus = single("src/STADE.jl", "corpus", "", "corpus")
slurm(name) = parse(Int, get(ENV, name, "0"))
cpus = max(1, slurm("SLURM_CPUS_ON_NODE"))
mem = slurm("SLURM_MEM_PER_NODE") > 0 ? slurm("SLURM_MEM_PER_NODE") : slurm("SLURM_MEM_PER_CPU") * cpus
# one process for each core and for each 5 GB, at most 4
jobs = clamp(min(cpus, mem ÷ 5000), 1, 4)
cursor = Ref(@FIRST@)
function lane(k)
    out = joinpath(root, "seeds$k.txt")
    while time() < deadline - 150 && cursor[] <= @LAST@
        next = cursor[]; top = min(next + 39, @LAST@); cursor[] = top + 1
        while next <= top && time() < deadline - 150
            before = length(lines(out))
            code = watched(child("src/STADE.jl", "seeds", next, top, out), out, joinpath(root, "log$k.txt"))
            new = lines(out)[before+1:end]
            started = [parse(Int, l[7:end]) for l in new if startswith(l, "START ")]
            if isempty(started)
                time() < deadline && push!(died, "a child started no seed from $next: $code")
                return
            end
            finished = Set(parse(Int, first(split(l[6:end]))) for l in new if startswith(l, "DONE "))
            maximum(started) in finished || push!(died, "seed $(maximum(started)): the child ended with exit code and signal $code")
            next = maximum(started) + 1
        end
    end
end
results = if isempty(LIST)
    @sync for k in 1:jobs
        @async lane(k)
    end
    reduce(vcat, [done_of(joinpath(root, "seeds$k.txt")) for k in 1:jobs])
else
    single("src/STADE.jl", "list", LIST, "listed")
end
status = Dict{String,Int}(); configs = Dict{String,Int}(); problems = String[]
for l in results
    label, rest = split(l, " "; limit = 2)
    parts = split(rest, "|")
    status[parts[1]] = get(status, parts[1], 0) + 1
    for part in parts[2:end]
        m = match(r"^([a-z_]+)=([a-z_]+)", part)
        key = m === nothing ? "unparsed" : "$(m[1]) $(m[2])"
        configs[key] = get(configs, key, 0) + 1
    end
    occursin(r"=(wrong|crash)|harness_error", rest) && push!(problems, l)
end
esc(s) = "\"" * join(c == '"' ? "\\\"" : c == '\\' ? "\\\\" : c == '\n' ? "\\n" : c < ' ' ? " " : string(c) for c in s) * "\""
list(v) = "[" * join(esc.(v), ",") * "]"
dict(d) = "{" * join([esc(k) * ":" * string(d[k]) for k in sort(collect(keys(d)))], ",") * "}"
logs = vcat(log, [joinpath(root, "log$k.txt") for k in 1:jobs])
tail = join([isfile(f) ? last(read(f, String), 800) : "" for f in (log, joinpath(root, "log1.txt"))], "\n")
all_lines = reduce(vcat, [isfile(f) ? readlines(f) : String[] for f in logs])
device = [l for l in all_lines if startswith(l, "device:")]
println("{\"seconds\":", round(Int, time() - start), ",\"device\":", esc(isempty(device) ? "" : device[1]), ",\"seeds_done\":", length(results),
        ",\"warmup_s\":", warmup, ",\"seeds_asked\":", isempty(LIST) ? @LAST@ - @FIRST@ + 1 : length(split(LIST, ",")), ",\"processes\":", jobs, ",\"cpus\":", cpus, ",\"mem_mb\":", mem, ",\"status\":", dict(status), ",\"configs\":", dict(configs), ",\"died\":", list(died),
        ",\"n_problems\":", length(problems), ",\"problems\":", list(first(problems, 40)),
        ",\"control\":", list(control), ",\"corpus\":", list(corpus), ",\"children\":", list(children), ",\"log_tail\":", esc(tail), "}")
rm(root; recursive = true, force = true)
