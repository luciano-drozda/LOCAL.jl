"""Builds the script of the configs L, K and W of the job that measures the live peak of the temporary arrays (see results/zfill_2026-11-29/LIVE.md).
Usage: python3 patch_trackfree.py IN.jl OUT.jl
In the functions NAME_cuda (primal) and NAME_b_cuda (adjoint) of a generated runner script, it replaces `CUDA.unsafe_free!(X)` by `_track_free!(X)`.
`_track_free!` is in gpu/runner_body.jl (the script must end with the runner of this version: use tools/swap_runner.py). With the environment
STADE_TRACK_FREE=1 the runner records the largest number of bytes that one call holds at one time. With 2 it does not subtract the frees (control).
The script stops if it finds no `CUDA.unsafe_free!` in these two functions, or if the number of replacements in the output differs from the number in the input."""
import re, sys
if len(sys.argv) != 3:
    sys.exit(__doc__)
src = open(sys.argv[1]).read()
name = re.search(r'const NAME = "([^"]+)"', src).group(1)
n_in = n_out = 0
out = src
for fn in (name + "_cuda", name + "_b_cuda"):
    m = re.search(r"^function %s\(.*?^end\n" % re.escape(fn), out, re.S | re.M)
    if not m:
        continue
    body = m.group(0)
    k = body.count("CUDA.unsafe_free!(")
    n_in += k
    new = body.replace("CUDA.unsafe_free!(", "_track_free!(")
    n_out += new.count("_track_free!(")
    out = out.replace(body, new)
if n_in == 0:
    sys.exit("no CUDA.unsafe_free! in %s_cuda or %s_b_cuda: nothing to track" % (name, name))
if n_out != n_in or "CUDA.unsafe_free!(" in "".join(re.findall(r"^function %s(?:_b)?_cuda\(.*?^end\n" % re.escape(name), out, re.S | re.M)):
    sys.exit("replacement count differs")
open(sys.argv[2], "w").write(out)
print("replaced %d CUDA.unsafe_free! in %s" % (n_in, name))
