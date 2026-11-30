# Winograd single layer on the V100: no gain in STADE (2026-11-30)

I did not change STADE. This report answers one question: does a Winograd F(2x2,3x3) form of the 3x3 convolution bring STADE closer to JAX in Float32?

Data: job WINO1 (Slurm 2105669, 657 s, node krakengpu1, V100-PCIE-16GB, STADE config S and T, JAX config J32). Files: `WINO1_result.json`, `WINO1_plan.tsv`, `WINO1_versions.json`. The job ran from a tree with uncommitted changes (`stade_dirty = true` in the versions file). The two kernels are in `kernels/nn/conv3x3.jl` (direct loop) and `kernels/nn/conv3x3w.jl` (Winograd), made by `tools/gen_wino_kernel.py`.

## 1. Result

The Winograd form is slower than the direct form in the STADE adjoint at all four sizes. It is also slower in the STADE primal at all four sizes. The direct form is also slower than JAX at all four sizes.

Median time in ms (Float32, one layer: 3x3 convolution, replicate padding, bias, relu). Config S for the primal, config S for the adjoint (config T gives the same values within 8 %).

| Size | Primal direct | Primal Winograd | Primal JAX | Adjoint direct | Adjoint Winograd | Adjoint JAX | Direct / JAX | Winograd / JAX | Winograd / direct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bench_n256_c16 | 0.198 | 0.450 | 0.151 | 1.346 | 1.795 | 0.367 | 3.7 | 4.9 | 1.33 |
| bench_n128_c32 | 0.147 | 0.339 | 0.123 | 0.627 | 1.242 | 0.256 | 2.4 | 4.9 | 1.98 |
| bench_n64_c64 | 0.141 | 0.182 | 0.122 | 0.472 | 1.104 | 0.223 | 2.1 | 5.0 | 2.34 |
| bench_n32_c128 | 0.186 | 0.232 | 0.130 | 0.414 | 1.805 | 0.240 | 1.7 | 7.5 | 4.36 |

JAX gives the same time for both kernels (it runs the same convolution). The adjoint columns are the times that matter for the gap of unet2.

## 2. Checks

- CPU parity against JAX at the size small: both kernels pass (primal 4e-16, gradient 6e-16 for the direct form and 3e-16 for the Winograd form). Test: `reference/parity_jax.py`. The scratch arrays `uu`, `vv`, `mm` of the Winograd form have a zero seed in this test.
- On the GPU, the gradient check against the CPU ran at the size tiny only. Relative error 5.4e-07 (direct) and 1.3e-06 (Winograd). The benchmark sizes have no CPU check in this job.
- Both runs changed a nonzero number of elements.

## 3. What I know and what I do not know

Known:
- The generated Winograd adjoint uses 64 cuBLAS gemm calls and 552 kernel launches. The direct adjoint uses 32 launches and no gemm call (count of the generated code).
- The Winograd form needs scratch arrays that are 4 times the size of the layer input (the transformed tensors). The STADE stack of the Winograd form is empty. The stack of the direct form is 0.5 to 4.2 MB.

Not known:
- I did not profile the Winograd runs with nsys or ncu. I do not know which part of the 1.1 to 1.8 ms is the cost of the gemm calls, of the transform kernels or of the memory traffic. I think the number of launches and the small gemm sizes play a role, but I did not test this.
- The ratio Winograd / direct grows from 1.3 to 4.4 when the channel count grows from 16 to 128. I did not find the cause.

## 4. Decision

I did not write the full network ("unetwinograd"). The single layer shows no gain, so a network of ten such layers would be slower than the direct `unet2`. The task stops here.

Open options, each a decision for the owner and not tested:
1. A batched Float32 cuBLAS product for the 16 products of the Winograd form. The existing batched path is Float64 only and tied to the attention head layout.
2. A library call for the convolution (the im2col route was closed by the owner earlier).
