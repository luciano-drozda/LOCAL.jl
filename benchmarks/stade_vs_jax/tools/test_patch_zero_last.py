"""Tests of patch_zero_last.py. Run: python3 test_patch_zero_last.py
Each guard has a kernel that must stay unchanged. The same kernel must change when that guard is off (sabotage test)."""
import collections, sys
from patch_zero_last import patch_kernel

def kern(*body):
    return "function cuda_kernel_t_b_1!(x, y, z)\n    @inbounds begin\n" + "\n".join("            " + b for b in body) + "\n            return nothing\n        end\nend\n"

CASES = {
    "moves":   (kern("p = 3", "a = x[p]", "x[p] = 0.0f0", "CUDA.@atomic y[p] += a"), None),
    "array":   (kern("p = 3", "x[p] = 0.0f0", "a = x[p + 1]", "y[p] = a"), "array"),
    "index":   (kern("p = 3", "x[p] = 0.0f0", "p = p + 1", "y[p] = 1.0f0"), "index"),
    "return":  (kern("p = 3", "x[p] = 0.0f0", "if p > 5", "    return nothing", "end", "y[p] = 1.0f0"), "return"),
    "nested":  (kern("p = 3", "if p > 1", "    x[p] = 0.0f0", "end", "y[p] = 1.0f0"), None),
    "last":    (kern("p = 3", "y[p] = 1.0f0", "x[p] = 0.0f0"), None),
}

def run(text, off=()):
    st = collections.Counter(); return patch_kernel(text, st, off), st

bad = 0
def check(ok, msg):
    global bad; print(("PASS " if ok else "FAIL ") + msg); bad += not ok

t, _ = CASES["moves"]; new, st = run(t)
check(new != t and new.split("\n")[-5].strip() == "x[p] = 0.0f0" and st["moved"] == 1, "plain store moves to the end")
check(new.count("return nothing") == 1 and new.index("x[p] = 0.0f0") > new.index("CUDA.@atomic"), "order of other statements kept")
for name in ("array", "index", "return"):
    t, g = CASES[name]
    new, st = run(t); check(new == t and st["moved"] == 0, name + " guard blocks the move")
    new, st = run(t, (g,)); check(new != t and st["moved"] == 1, name + " guard off: the move happens (sabotage caught)")
for name in ("nested", "last"):
    t, _ = CASES[name]; new, st = run(t); check(new == t, name + " store untouched")
# two stores keep their relative order
t = kern("p = 3", "x[p] = 0.0f0", "w[p] = 0.0f0", "y[p] = 1.0f0")
new, st = run(t); L = [l.strip() for l in new.split("\n")]
check(st["moved"] == 2 and L.index("x[p] = 0.0f0") < L.index("w[p] = 0.0f0") and L.index("w[p] = 0.0f0") > L.index("y[p] = 1.0f0"), "two stores keep their order")
sys.exit(bad)
