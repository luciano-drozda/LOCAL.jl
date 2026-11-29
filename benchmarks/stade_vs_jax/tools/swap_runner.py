"""Puts a new runner body into generated STADE scripts, without generating them again (the generator takes 20 minutes for 14 kernels).
Usage: python3 swap_runner.py OLD_RUNNER.jl NEW_RUNNER.jl IN.jl OUT.jl
A generated script ends with the runner body (make_scripts.jl appends gpu/runner_body.jl). The script stops if IN.jl does not end with OLD_RUNNER.jl.
Check of the method: generate one script again with STADE_RUNNER=NEW_RUNNER.jl and compare it with the swapped one (they must be equal)."""
import sys
old, new = open(sys.argv[1]).read(), open(sys.argv[2]).read()
s = open(sys.argv[3]).read()
if not s.endswith(old):
    sys.exit(f"{sys.argv[3]} does not end with the old runner body")
open(sys.argv[4], "w").write(s[: len(s) - len(old)] + new)
