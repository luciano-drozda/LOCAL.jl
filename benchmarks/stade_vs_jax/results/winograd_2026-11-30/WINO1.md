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

## 5. Profile and cuBLAS test (jobs WINO2 and WINO3, added later the same day)

Job WINO2 (Slurm 2105674, nsys, `WINO2_nsys_result.json`) profiled the Winograd and direct layers in STADE config S and JAX at n128_c32 and n32_c128. Job WINO3 (Slurm 2105680, `WINO3_cublas_result.json`) ran the Winograd layer in config U. Config U is config S with the `cublas` threshold of `stade_gpu` set to 1, so that every contraction can go to cuBLAS (`STADE_CUBLAS=1` in the kit, opt-in). STADE is not changed. Both jobs ran from a tree with uncommitted changes.

Section 3 said that I did not profile the Winograd runs. This is now measured. The count of 64 gemm calls in section 3 came from the generated code. Each call has a run-time guard on the size (M x N x K at least the threshold, 2^26 by default).

GPU time per call (nsys, 3 calls) and wall time per call (time phase), adjoint, in ms:

| Layer | Config | Kernel launches | GPU time | Wall time |
|---|---|---:|---:|---:|
| n128_c32 | direct, S | 4 | 0.665 | 0.627 |
| n128_c32 | Winograd, S (default threshold) | 69 | 1.244 | 1.242 |
| n128_c32 | Winograd, U (cuBLAS) | 101 | 0.794 | 1.702 |
| n128_c32 | JAX | 9 | 0.152 | 0.256 |
| n32_c128 | direct, S | 4 | 0.396 | 0.414 |
| n32_c128 | Winograd, S (default threshold) | 37 | 1.909 | 1.805 |
| n32_c128 | Winograd, U (cuBLAS) | 69 | 1.874 | 2.106 |
| n32_c128 | JAX | 12 | 0.130 | 0.240 |

What the numbers show:

- With the default threshold, no cuBLAS call runs. The 16 products of each stage stay in the contraction kernels of STADE. At n32_c128 one adjoint product kernel takes about 105 us for 8.4 MFLOP, which is about 80 GFLOP/s. The Winograd adjoint launches 37 to 69 kernels, not 552 (the 552 was the count in the generated code, with all branches).
- With config U at n128_c32, 48 cuBLAS calls run (16 each for the forward product and the two adjoint products), with 16 extra cuBLAS split-K reduction kernels. The GPU time falls from 1.24 to 0.79 ms. This is still above the direct form (0.67 ms) and 5.2 times the JAX GPU time. The wall time (1.70 ms) is 0.9 ms above the GPU time. I think the cost is on the host (about 100 launches and one array allocation in the generated code for each cuBLAS call), but I did not measure the host side.
- With config U at n32_c128, only the 16 forward products go to cuBLAS (0.11 ms). The 32 adjoint products stay in STADE kernels (about 105 us each) and the GPU time does not change (1.87 ms). I did not find why these adjoint products do not reach cuBLAS at this size and do reach it at n128_c32.
- The JAX adjoint at both sizes is one Winograd cuDNN kernel type plus a few small kernels (0.13 to 0.15 ms).

Conclusion: the decision of section 4 stands, with a better cause. The Winograd form in STADE is slower than the direct form because its 16 small products run at low efficiency in the STADE kernels, and when cuBLAS runs them the GPU time is still not below the direct form and the wall time is higher. A batched Float32 product would remove the number of launches and the split-K kernels. I do not know whether it would bring the Winograd form below the direct form, so I cannot recommend it from these data.
