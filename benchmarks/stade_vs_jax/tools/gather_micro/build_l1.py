"""Builds the payload of the level-1 micro-benchmark of the multigrid adjoint.
Usage: python3 build_l1.py GEN_L.jl GEN_M.jl OUT_DIR SIZES
  GEN_L.jl  generated script of the variant L (level 6, no fold): the gather kernel b_67 and the residual kernel b_68 are copied from it
  GEN_M.jl  generated script of the variant M (level 6 with the fold): the fold kernel b_68 is copied from it
  SIZES     comma list of n, for example 511,1023,2047. For each n the script gets a copy of each kernel with n1, ld1 and o1 replaced by constants.
It writes OUT_DIR/gather_micro_l1.jl and OUT_DIR/job.json (a gpu_v100 payload)."""
import json, os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
srcL = open(sys.argv[1]).read().split("\n"); srcM = open(sys.argv[2]).read().split("\n")
out = sys.argv[3]; sizes = [int(x) for x in sys.argv[4].split(",")]
os.makedirs(out, exist_ok=True)

def grab(src, num):
    a = next(i for i, l in enumerate(src) if l.startswith("function cuda_kernel_mg2d_poisson_b_%d!(" % num))
    b = next(i for i in range(a, len(src)) if src[i] == "end")
    return "\n".join(src[a:b + 1])

def rename(k, num, name):
    return k.replace("cuda_kernel_mg2d_poisson_b_%d!" % num, name)

def const_version(k, name, n):
    """Drops n1, ld1 and o1 from the argument list and puts their values into the body (level 1: o1 = 0, ld1 = n + 2)."""
    head, body = k.split("\n", 1)
    m = re.match(r"function (\S+)\((.*)\)$", head.strip()); assert m, head
    args = [a.strip() for a in m.group(2).split(",")]
    assert {"n1", "ld1", "o1"} <= set(args), args
    args = [a for a in args if a not in ("n1", "ld1", "o1")]
    for var, val in (("n1", str(n)), ("ld1", str(n + 2)), ("o1", "0")):
        body = re.sub(r"\b%s\b" % var, val, body)
    return "function %s(%s)\n%s" % (name, ", ".join(args), body)

G = grab(srcL, 67); R = grab(srcL, 68); F = grab(srcM, 68)
# checks on what was copied: the gather kernel has no atomic add and reads ub only; the fold kernel has no atomic add; the residual kernel has one
assert "CUDA.@atomic" not in G and "__gf_1" in G and G.count("ub[") >= 5, "kernel b_67 of L is not the gather kernel"
assert "CUDA.@atomic" not in F and "__gf_2" in F and "tb[__gf_2 + ld1]" in F, "kernel b_68 of M is not the fold kernel"
assert R.count("CUDA.@atomic") == 1 and "__gr_1" in R, "kernel b_68 of L is not the residual kernel"
gen = ["# ---- kernels copied from the generated scripts ----",
       "# G: gather kernel b_67 of the script L (adds the five-point sum of ub into tb)",
       rename(G, 67, "k_g0!"),
       "# F: fold kernel b_68 of the script M (gather of tb into ub, with the zero of ub and the update of fb)",
       rename(F, 68, "k_f0!"),
       "# R: residual kernel b_68 of the script L (zero of ub and the own term of fb, one atomic add): the second kernel of the split in L",
       rename(R, 68, "k_r0!")]
for n in sizes:
    gen += ["# constants for n = %d" % n, const_version(G, "k_g0_n%d!" % n, n), const_version(F, "k_f0_n%d!" % n, n)]
gen = "\n".join(gen) + "\n"
# variants: launch lines. The generated kernels are launched like the host code of the script: threads = nthread_per_block, blocks = cld(count, threads)
v = []
for T in (128, 256, 512):
    v.append('add!("g0_generated_T%d", "g", "generated_runtime", (fb, tb, ub, hh, n) -> @l1(%d, ng(n), k_g0!(n + 2, n, 0, tb, ub)))' % (T, T))
    v.append('add!("f0_generated_T%d", "f", "generated_runtime", (fb, tb, ub, hh, n) -> @l1(%d, ng(n), k_f0!(fb, hh, n + 2, n, 0, tb, ub)))' % (T, T))
v.append('add!("r0_generated_T256", "r", "generated_runtime", (fb, tb, ub, hh, n) -> @l1(256, n * n, k_r0!(fb, hh, n + 2, n, 0, ub)))')
for n in sizes:
    for T in (128, 256, 512):
        v.append('n == %d && add!("g0c_generated_const_T%d", "g", "generated_const", (fb, tb, ub, hh, n) -> @l1(%d, ng(n), k_g0_n%d!(tb, ub)))' % (n, T, T, n))
        v.append('n == %d && add!("f0c_generated_const_T%d", "f", "generated_const", (fb, tb, ub, hh, n) -> @l1(%d, ng(n), k_f0_n%d!(fb, hh, tb, ub)))' % (n, T, T, n))
# the variants that depend on n are added at run time: FORMS is rebuilt for each n in the driver
d = open(os.path.join(here, "driver_l1.jl")).read()
d = d.replace("#@@CORE@@", open(os.path.join(here, "core.jl")).read()).replace("#@@GENERATED@@", gen)
d = d.replace("#@@VARIANTS@@", "\n".join(vv for vv in v if not vv.startswith("n == ")))
const_lines = [vv for vv in v if vv.startswith("n == ")]
d = d.replace("#@@CONSTVARIANTS@@", "\n".join("    " + vv.replace("add!(", "add2!(") for vv in const_lines))
open(os.path.join(out, "gather_micro_l1.jl"), "w").write(d)
json.dump({"input": {"_script": d, "_topology": "gpu_v100"}}, open(os.path.join(out, "job.json"), "w"))
print("written", out, len(d), "bytes,", len(const_lines), "constant variants")
