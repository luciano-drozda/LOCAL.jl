# Shared by the sabotage phase of the validate_*.jl scripts (v0.4.74, tests only; nothing here is part of STADE.jl).
#
# A sabotage case rewrites one guard in a copy of src/STADE.jl and expects some check to fail. Two helpers make that cheaper
# without changing what is expected:
#
#   sab_read(script)        runs the sabotaged script in a fresh Julia process and returns its output. The first line that starts with
#                           "FAIL" ends the run ("RESULT 1" is returned): the case is caught and the checks after it add nothing.
#                           A run that never prints FAIL is read to the end, so a case that is NOT caught still runs every check.
#                           SAB_NOFF=1 reads to the end in every case. A run that stops with a Julia error gives "ERR", which the callers
#                           count as caught. A copy of STADE.jl that does not load is the exception: it gives "RESULT 0", so the case is
#                           not caught, because a broken replacement tests no guard. A run that dies with no Julia error and no FAIL line
#                           (a signal, a silent exit) proves nothing: it runs once more, and a second death gives "RESULT 0".
#   sab_phase_sum(file, label, fs)
#                           runs the check phases `fs` of one test file. When sabotage_phases.tsv names the phase that catches
#                           (file, label), only that phase runs. A case without an entry runs every phase, and SAB_ALL_PHASES=1
#                           runs every phase for every case.
#
# sabotage_phases.tsv is written by sab_phase_map.jl from a run with SAB_MAP=1 (each phase is run alone and its failure count and time are
# printed as SABMAP lines). To refresh it after a case or a check phase changes, run that tool; a stale entry can only make a case run one phase
# that no longer catches it, and the case then shows up as NOT CAUGHT.
isdefined(@__MODULE__, :sab_read) || begin

# true when the file that the script includes first (the sabotaged copy) stopped with an error while it loaded
function sab_load_failed(script::String, errors::String)
    m = match(r"include\(\"((?:[^\"\\]|\\.)*)\"\)", script)
    return m !== nothing && occursin("in expression starting at " * m.captures[1] * ":", errors)
end

# one run of the script: `state` is :done, :caught (a FAIL line), :error (a Julia error), :loadfail, or :died (it stopped with none of these)
function sab_run(script::String, noff::Bool)
    buf = IOBuffer()
    errpath = tempname()
    failed = false
    try
        proc = open(Base.pipeline(`$(Base.julia_cmd()) --startup-file=no -e $script`; stderr = errpath))
        for l in eachline(proc)
            startswith(l, "SABMAP") && println(l)
            if startswith(l, "FAIL")
                failed = true
                if !noff
                    kill(proc)
                    return (state = :caught, out = "", how = "")
                end
            end
            println(buf, l)
        end
        wait(proc)
        success(proc) && return (state = :done, out = String(take!(buf)), how = "")
        errors = read(errpath, String)
        sab_load_failed(script, errors) && return (state = :loadfail, out = "", how = "")
        failed && return (state = :caught, out = "", how = "")
        occursin(r"^ERROR:"m, errors) && return (state = :error, out = "", how = "")
        return (state = :died, out = "", how = "signal $(proc.termsignal), exit code $(proc.exitcode)")
    catch e
        e isa InterruptException && rethrow()
        return (state = :died, out = "", how = first(sprint(showerror, e), 150))
    finally
        rm(errpath; force = true)
    end
end

function sab_read(script::String)
    noff = get(ENV, "SAB_NOFF", "") == "1"
    how = ""
    for attempt in 1:2
        r = sab_run(script, noff)
        r.state == :done && return r.out
        r.state == :caught && return "RESULT 1\n"
        r.state == :error && return "ERR"
        if r.state == :loadfail
            println("FAIL  the sabotaged copy of STADE.jl does not load: the replacement is broken")
            return "RESULT 0\n"
        end
        how = r.how
        attempt == 1 && println("note  the sabotaged run died without a Julia error ($how): it runs again")
    end
    println("FAIL  the sabotaged run died twice without a Julia error ($how): the case is not caught")
    return "RESULT 0\n"
end

function sab_phase_map()
    m = Dict{Tuple{String,String},Int}()
    path = joinpath(@__DIR__, "sabotage_phases.tsv")
    isfile(path) || return m
    for l in eachline(path)
        (isempty(l) || startswith(l, "#")) && continue
        p = split(l, '\t')
        length(p) == 3 && (m[(String(p[1]), String(p[2]))] = parse(Int, p[3]))
    end
    return m
end

function sab_phase_sum(file::String, label::String, fs)
    if get(ENV, "SAB_MAP", "") == "1"
        tot = 0
        for (i, f) in enumerate(fs)
            t0 = time()
            n = try f() catch; 1 end
            println("SABMAP\t", file, "\t", label, "\t", i, "\t", n, "\t", round(time() - t0, digits = 1))
            tot += n
        end
        return tot
    end
    idx = get(ENV, "SAB_ALL_PHASES", "") == "1" ? 0 : get(sab_phase_map(), (file, label), 0)
    idx in 1:length(fs) && return fs[idx]()
    return sum(f() for f in fs)
end

end
