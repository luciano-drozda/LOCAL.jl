"""Builds the payload of the gather micro-benchmark.
Usage: python3 build.py GENERATED_SCRIPT.jl OUT_DIR [driver.jl|driver_chain.jl]
It copies the kernel cuda_kernel_mg2d_poisson_b_67! from the generated script (as `k_atomic!`, and as `k_plain!` without the atomic adds),
puts core.jl and the generated kernels into driver.jl, and writes OUT_DIR/gather_micro.jl and OUT_DIR/job.json (a gpu_v100 payload)."""
import json, os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
src = open(sys.argv[1]).read().split("\n")
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
a = next(i for i, l in enumerate(src) if l.startswith("function cuda_kernel_mg2d_poisson_b_67!("))
b = next(i for i in range(a, len(src)) if src[i] == "end")
k = "\n".join(src[a:b + 1])
assert k.count("CUDA.@atomic") == 6, k
ka = k.replace("cuda_kernel_mg2d_poisson_b_67!", "k_atomic!")
kp = k.replace("cuda_kernel_mg2d_poisson_b_67!", "k_plain!").replace("CUDA.@atomic ", "")
assert "CUDA.@atomic" not in kp
gen = "# ---- generated kernel (copy of cuda_kernel_mg2d_poisson_b_67! of the script T), and the same with plain adds ----\n" + ka + "\n\n" + kp + "\n"
drv = sys.argv[3] if len(sys.argv) > 3 else "driver.jl"
d = open(os.path.join(here, drv)).read()
d = d.replace("#@@CORE@@", open(os.path.join(here, "core.jl")).read()).replace("#@@GENERATED@@", gen)
open(os.path.join(out, "gather_micro.jl"), "w").write(d)
json.dump({"input": {"_script": d, "_topology": "gpu_v100"}}, open(os.path.join(out, "job.json"), "w"))
print("written", out, len(d), "bytes")
