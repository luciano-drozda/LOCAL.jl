# Driver of one fixed-point device-validation job. It is the "_script" of a gpu_v100 payload (tools/build_fp_device_job.py fills the __TOKENS__).
# It unpacks a bundle (src/STADE.jl and test/ with the fixed-point corpora) under $WORK, runs test/validate_fixedpoint_device.jl on the attached GPU in one Julia process,
# and prints ONE JSON line: the exit code, the seconds, the summary lines, every result line of the validators, and the tail of the log.
using Base64
const TGZ = "__TGZ__"
const HARD_S = __HARD_S__
const NAMES = "__NAMES__"
function esc(s)
    io = IOBuffer(); write(io, '"')
    for c in String(s)
        c == '"' ? write(io, "\\\"") : c == '\\' ? write(io, "\\\\") : c == '\n' ? write(io, "\\n") : (c < ' ' ? write(io, ' ') : write(io, c))
    end
    write(io, '"'); return String(take!(io))
end
function main()
    work = get(ENV, "WORK", "/tmp")
    root = joinpath(work, "stade_fp_device_runs"); mkpath(root)
    dir = mktempdir(root)
    write(joinpath(dir, "b.tgz"), base64decode(TGZ))
    run(`tar xf $(joinpath(dir, "b.tgz")) -C $dir`)
    tdir = joinpath(dir, "test")
    logf = joinpath(dir, "fp.log")
    t0 = time()
    names = split(NAMES)
    cmd = setenv(`timeout -k 30 $HARD_S $(Base.julia_cmd()) --project=$(Base.active_project()) validate_fixedpoint_device.jl $names`, merge(ENV, Dict("JULIA_PKG_OFFLINE" => "true")); dir = tdir)
    p = run(pipeline(ignorestatus(cmd); stdout = logf, stderr = joinpath(dir, "fp.err")))
    secs = round(time() - t0; digits = 1)
    log = read(logf, String); err = isfile(joinpath(dir, "fp.err")) ? read(joinpath(dir, "fp.err"), String) : ""
    lines = split(log, "\n")
    res = [l for l in lines if occursin(r"\b(cuda|jacc)\b", l) && (occursin("err=", l) || occursin("NOT OK", l) || occursin("skipped", l))]
    bad = [l for l in lines if startswith(l, "NOT OK")]
    summ = [l for l in lines if occursin(r"^validate_fixedpoint|^device:", l)]
    println("{\"host\":" * esc(gethostname()) * ",\"slurm_job\":" * esc(get(ENV, "SLURM_JOB_ID", "")) * ",\"seconds\":" * string(secs) *
            ",\"exit\":" * string(p.exitcode) * ",\"names\":" * esc(NAMES) * ",\"summary\":" * esc(join(summ, " | ")) *
            ",\"results\":[" * join((esc(l) for l in res), ",") * "],\"not_ok\":[" * join((esc(first(l, 600)) for l in bad), ",") *
            "],\"log_tail\":" * esc(log[max(1, end - 3000):end]) * ",\"err_tail\":" * esc(err[max(1, end - 3000):end]) * "}")
end
main()
