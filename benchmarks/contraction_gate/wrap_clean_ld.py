#!/usr/bin/env python3
"""Wraps the _script of a gpu_v100 payload so that it runs in a child Julia process with a clean library path.
The job library path holds the hpc_sdk cuBLAS, which breaks some shapes (results/PF21.json). The child gets LD_LIBRARY_PATH
without the entries that contain hpc_sdk, nvidia or cuda.
Usage: wrap_clean_ld.py IN.json OUT.json"""
import json, sys
d = json.load(open(sys.argv[1]))
inner = d["input"]["_script"]
wrapper = '''
inner = %s
f = joinpath(get(ENV, "WORK", "/tmp"), "clean_ld_inner_" * string(getpid()) * ".jl")
write(f, inner)
ld = join(filter(p -> !occursin(r"hpc_sdk|nvidia|cuda", p), split(get(ENV, "LD_LIBRARY_PATH", ""), ':')), ':')
cmd = setenv(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $f $(isempty(ARGS) ? "" : ARGS[1])`, merge(ENV, Dict("LD_LIBRARY_PATH" => ld)))
out = read(pipeline(ignorestatus(cmd); stderr = stderr), String)
rm(f; force = true)
print(out)
''' % json.dumps(inner).replace("$", "\\$")
d["input"]["_script"] = wrapper
json.dump(d, open(sys.argv[2], "w"))
