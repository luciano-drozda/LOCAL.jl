# STADE, Enzyme.jl and Reactant on four kernels (V100)

This folder is Part B of `../PLAN_scaling_and_enzyme.md`.
It compares the speed and the GPU memory of three tools that compute the same gradient.

## Main results

The ratios below divide the time of a tool by the time of the faster STADE configuration.

| Kernel | Enzyme (best port) | Reactant |
|---|---|---|
| `mpnn_gather` | 2.9 to 3.1 | 1.55 at 1e5 nodes, out of memory at 1e6 |
| `mg2d_poisson` | 1.6 to 1.8 | 0.82 to 2.1 |
| `mlp3` | 11 to 16 | 1.06 to 1.07, out of memory at 79M |
| `transformer_block` | 30 to 67 | 0.88 to 1.03, out of memory at d = 2048 |

- STADE is faster than the Enzyme ports at all 11 sizes.
- Reactant can also differentiate the CUDA.jl kernels themselves. At full size, three kernels need changes, and one change avoids a silent wrong result. See "Reactant on the CUDA.jl kernels".
- Reactant is close to STADE on `mlp3` and `transformer_block` at the sizes that fit. It is faster at d = 1024 (18.3 ms against 20.8 ms).
- Reactant is faster than STADE on `mg2d_poisson` at n = 2047 (17.2 ms against 21 ms). It is slower at the two smaller sizes.
- The store-free Enzyme port reads less GPU memory than STADE C at 7 of its 8 sizes. STADE allocates temporary arrays in each call (939 MB at d = 2048). The exception is d = 1024. See "Open points".
- The first call of the store-free port takes 36 to 50 s. The first call of STADE takes 8 to 41 s.
- The first Enzyme port of `mpnn_gather` was about 1900 times slower than STADE. The cause was the port, not Enzyme alone. See "The Enzyme ports".

All gradients of all tools agree with STADE C to 1.1e-10 or better (relative difference).
The plan asks for 1e-10. One case is just above it: the Enzyme port of `mg2d_poisson` at n = 2047 (1.05e-10).

## What ran

- **Kernels:** `mpnn_gather`, `mg2d_poisson`, `mlp3` and `transformer_block` from `../stade_vs_jax/kernels`, at 11 sizes (`../stade_vs_jax/tools/inputs.jl`).
- **GPU:** Tesla V100-PCIE-16GB, Float64.
- **Versions:** Julia 1.11.9, CUDA.jl 6.5.1, Enzyme.jl 0.13.228, STADE 0.10.33.
- **Reactant:** version 0.2.320 with Enzyme.jl 0.13.220. It runs in a temporary copy of the `@reactant` environment, with NNlib 0.9.62 added.

| Variant | What it is |
|---|---|
| STADE C | The generated CUDA adjoint with `keep_push_pop=false` and `fuse_ii_loops=true`. |
| STADE A | STADE C with `primal_outputs=false` and `fresh_gradient=true`. |
| Enzyme direct | The loops of the kernel as CUDA.jl kernels. Enzyme differentiates each device kernel. |
| Enzyme store-free | A second port of the kernels that have inner loops. See below. |
| Reactant | Array forms of the kernels, compiled with `Reactant.@compile`, differentiated with Enzyme. |

All Enzyme and Reactant versions are ports that I wrote by hand. STADE needs no port.

## Protocol

- Each variant and size runs in its own process. Round 2 runs the variants in the reverse order.
- The gradient is that of `sum(seed .* output)`. The reset of the arrays is outside the timer.
- The first warm call sets the number of calls. Under 1 s: 4 warm-up and 30 timed calls. From 1 s to 5 s: 2 and 10. Over 5 s: 1 and 5.
- The timed loop stops after 180 s. So the slowest cases have fewer calls.
- The timer is the host clock with device synchronization.
- A table value is the mean of the medians of the rounds.

## Tables

`python3 tables.py` prints these tables from the files in `results/`.
The Reactant memory is the peak of the XLA allocator. The other columns are the memory that the driver reports as used.
These two readings are not the same measure.

### Gradient time
| Kernel | Size | STADE C | STADE A | Enzyme direct | Enzyme store-free | Reactant |
|---|---|---|---|---|---|---|
| mpnn_gather | 1e5 nodes | 3.09 ms | 3.08 ms | 5.79 s | 9.55 ms | 4.77 ms |
| mpnn_gather | 1e6 nodes | 28.8 ms | 28.7 ms | 57.4 s | 84.5 ms | out of memory |
| mg2d_poisson | n = 511 | 2.59 ms | 2.69 ms | 4.16 ms | - | 5.33 ms |
| mg2d_poisson | n = 1023 | 6.15 ms | 6.15 ms | 10.5 ms | - | 8.18 ms |
| mg2d_poisson | n = 2047 | 21 ms | 21 ms | 38.5 ms | - | 17.2 ms |
| mlp3 | 3M | 0.286 ms | 0.255 ms | 13.6 ms | 4.08 ms | 0.27 ms |
| mlp3 | 13M | 0.626 ms | 0.517 ms | 52.6 ms | 8.31 ms | 0.553 ms |
| mlp3 | 79M | 3.07 ms | 2.2 ms | 778 ms | 24.4 ms | out of memory |
| transformer_block | d = 512 | 3.67 ms | 3.49 ms | 4.97 s | 106 ms | 3.61 ms |
| transformer_block | d = 1024 | 22.1 ms | 20.8 ms | crash (1) | 1.02 s | 18.3 ms |
| transformer_block | d = 2048 | 66.8 ms | 61.6 ms | crash (1) | 4.13 s | out of memory |

### Ratio to the faster STADE configuration
| Kernel | Size | Enzyme direct | Enzyme store-free | Reactant |
|---|---|---|---|---|
| mpnn_gather | 1e5 nodes | 1.88e+03 | 3.1 | 1.55 |
| mpnn_gather | 1e6 nodes | 2e+03 | 2.95 | out of memory |
| mg2d_poisson | n = 511 | 1.6 | - | 2.06 |
| mg2d_poisson | n = 1023 | 1.71 | - | 1.33 |
| mg2d_poisson | n = 2047 | 1.84 | - | 0.821 |
| mlp3 | 3M | 53.6 | 16 | 1.06 |
| mlp3 | 13M | 102 | 16.1 | 1.07 |
| mlp3 | 79M | 354 | 11.1 | out of memory |
| transformer_block | d = 512 | 1.42e+03 | 30.2 | 1.03 |
| transformer_block | d = 1024 | crash (1) | 48.8 | 0.879 |
| transformer_block | d = 2048 | crash (1) | 67.2 | out of memory |

### Time before the first result (first call; for Reactant, compile and first call)
| Kernel | Size | STADE C | Enzyme direct | Enzyme store-free | Reactant |
|---|---|---|---|---|---|
| mpnn_gather | 1e5 nodes | 8 s | 272 s | 38 s | 22 s |
| mpnn_gather | 1e6 nodes | 9 s | 322 s | 38 s | out of memory |
| mg2d_poisson | n = 511 | 41 s | 36 s | - | 106 s |
| mg2d_poisson | n = 1023 | 41 s | 36 s | - | 129 s |
| mg2d_poisson | n = 2047 | 41 s | 36 s | - | 113 s |
| mlp3 | 3M | 19 s | 177 s | 36 s | 13 s |
| mlp3 | 13M | 19 s | 177 s | 36 s | 14 s |
| mlp3 | 79M | 19 s | 178 s | 37 s | out of memory |
| transformer_block | d = 512 | 39 s | 129 s | 48 s | 33 s |
| transformer_block | d = 1024 | 39 s | crash (1) | 48 s | 33 s |
| transformer_block | d = 2048 | 39 s | crash (1) | 50 s | out of memory |

### GPU memory (MB)
| Kernel | Size | STADE C | STADE A | Enzyme direct | Enzyme store-free | Reactant (XLA peak) |
|---|---|---|---|---|---|---|
| mpnn_gather | 1e5 nodes | 954 | 954 | 3091 | 887 | 1501 |
| mpnn_gather | 1e6 nodes | 3079 | 3079 | 4635 | 2431 | out of memory |
| mg2d_poisson | n = 511 | 721 | 721 | 719 | - | 513 |
| mg2d_poisson | n = 1023 | 788 | 788 | 786 | - | 2045 |
| mg2d_poisson | n = 2047 | 1057 | 1057 | 1055 | - | 8191 |
| mlp3 | 3M | 753 | 753 | 2955 | 713 | 907 |
| mlp3 | 13M | 921 | 921 | 3123 | 881 | 3626 |
| mlp3 | 79M | 1961 | 1961 | 4163 | 1921 | out of memory |
| transformer_block | d = 512 | 931 | 931 | 3058 | 853 | 1140 |
| transformer_block | d = 1024 | 1837 | 1837 | crash (1) | 14420 | 4811 |
| transformer_block | d = 2048 | 3381 | 3381 | crash (1) | 2498 | out of memory |

### STADE C: primal time, gradient/primal ratio, central difference
| Kernel | Size | Primal | C / primal | A / primal | Central difference |
|---|---|---|---|---|---|
| mpnn_gather | 1e5 nodes | 0.384 ms | 8.0 | 8.0 | 6.7e-04 |
| mpnn_gather | 1e6 nodes | 3.49 ms | 8.2 | 8.2 | 5.4e-05 |
| mg2d_poisson | n = 511 | 1.12 ms | 2.3 | 2.4 | 9.7e-08 |
| mg2d_poisson | n = 1023 | 1.76 ms | 3.5 | 3.5 | 5.2e-07 |
| mg2d_poisson | n = 2047 | 4.75 ms | 4.4 | 4.4 | 2.2e-06 |
| mlp3 | 3M | 0.0956 ms | 3.0 | 2.7 | 6.5e-07 |
| mlp3 | 13M | 0.172 ms | 3.6 | 3.0 | 4.1e-08 |
| mlp3 | 79M | 0.782 ms | 3.9 | 2.8 | 1.7e-08 |
| transformer_block | d = 512 | 1.07 ms | 3.4 | 3.3 | 1.4e-09 |
| transformer_block | d = 1024 | 6.24 ms | 3.5 | 3.3 | 2.3e-09 |
| transformer_block | d = 2048 | 18.9 ms | 3.5 | 3.3 | 2.2e-09 |

### Largest gradient difference from STADE C, over all runs
| Variant | Difference |
|---|---|
| Enzyme | 1.0e-10 |
| Enzyme_storefree | 5.6e-14 |
| Enzyme_tuned | 9.0e-14 |
| Enzyme_unrolled | 6.0e-14 |
| Reactant | 7.4e-11 |
| STADE_A | 5.3e-11 |
| STADE_C | 3.8e-11 |

### Spread: largest (q3 - q1) / median and largest difference between the two rounds
| Variant | IQR | Rounds |
|---|---|---|
| STADE_C | 1.7 % | 5.0 % |
| STADE_A | 6.4 % | 0.5 % |
| Enzyme | 4.1 % | 4.3 % |
| Enzyme_storefree | 8.5 % | 2.1 % |
| Reactant | 43.6 % | 6.5 % |

"Crash (1)" means `CUDA error: illegal memory access (code 700)`. A dash means that the variant did not run.

## The Enzyme ports

### Direct port

Each loop of the kernel is one CUDA.jl kernel with the same statements (`enzyme_ports.jl`).
The chain of the loops is written by hand: the loops run, then their adjoints run in the reverse order.

This port is very slow when an iteration has an inner loop.
Enzyme then saves the values of the inner loop in the device heap for the reverse pass.
The device heap limit was 2048 MiB.
`mpnn_gather` took 5.8 s at 1e5 nodes.
`transformer_block` crashed at d = 1024 and d = 2048. I think that the heap was full, but I did not verify it.

`mg2d_poisson` has no inner loops. Its direct port is the only one.

### Store-free port

`ez_storefree.jl` changes one thing. The function that Enzyme differentiates returns the value of one iteration and writes no array.
The kernel writes the output outside Enzyme.
Enzyme can then read an input again in the reverse pass, so it saves no inner-loop values.

- The seed enters as a factor: Enzyme differentiates `seed * value` with an `Active` return.
- The function has a branch on a NaN seed that never runs. Without it, the kernels do not compile. Julia infers no return type for the device arrays, and `autodiff_deferred` needs one.
- These kernels keep the default device heap size. A compile without a GPU shows that they make no heap allocation.

### Variants of `mpnn_gather`

Two other changes to the direct port came first. They show where the time goes.

- **Tuned:** the loop lengths are compile-time constants, and the messages use one thread for each edge. This fixed only the message step.
- **Unrolled:** also, the two other inner loops are unrolled at compile time.

Time of each step, one call per step (ms):

| Size | Port | projections | messages | adjoint of update | adjoint of messages | adjoint of projections | Gradient |
|---|---|---|---|---|---|---|---|
| 1e5 nodes | Enzyme | 10.3 | 0.224 | 2.1e+03 | 2e+03 | 1.7e+03 | 5.79 s |
| 1e5 nodes | Enzyme_tuned | 10.2 | 0.246 | 2.08e+03 | 11.8 | 2e+03 | 4.17 s |
| 1e5 nodes | Enzyme_unrolled | 0.512 | 0.241 | 3.31 | 11.7 | 2.91 | 18.6 ms |
| 1e5 nodes | Enzyme_storefree | 0.108 | 0.194 | 3.57 | 2.53 | 3.09 | 9.55 ms |
| 1e6 nodes | Enzyme | 11.1 | 2.01 | 2.07e+04 | 1.95e+04 | 1.69e+04 | 57.3 s |
| 1e6 nodes | Enzyme_tuned | 10.7 | 2.28 | 2.09e+04 | 79.8 | 2.07e+04 | 41.6 s |
| 1e6 nodes | Enzyme_storefree | 0.626 | 1.99 | 32.5 | 20 | 28.8 | 84.5 ms |

## The Reactant forms

`tensor_forms.jl` writes each kernel with array operations (matrix products, gather, scatter, broadcasting), as JAX code does.
So Reactant does not run the loops of the kernel.

- Reactant ran out of GPU memory at three sizes: `mpnn_gather` 1e6, `mlp3` 79M and `transformer_block` d = 2048.
- The runs used `XLA_REACTANT_GPU_PREALLOCATE=false` and the default memory limit. I did not test a higher limit.
- The times of `mg2d_poisson` have two levels. At n = 511, many calls take 3.1 ms and many take 5.4 ms. The median is at the upper level. I do not know the cause.

## Reactant on the CUDA.jl kernels (raising)

Reactant has a second route. It takes CUDA.jl kernels and needs no array form.
I gave it the kernels of the direct Enzyme port (`raise_forms.jl`).

- **Raising:** Reactant turns the kernels into its own array program. Enzyme differentiates that program. The options are `raise=true raise_first=true`.
- **Kernel differentiation:** Enzyme differentiates the kernel bodies. The option is `optimize=:kernelad`.

Results at the full sizes:

- With no change to the kernels, raising compiles for `mpnn_gather` only.
- With a constant block size, the other three kernels also compile. `mg2d_poisson` also needs a change to its norm.
- Kernel differentiation works for `mg2d_poisson` only. For the other three, it stops with `parallel reductions not yet implemented`.
- All raised and kernel-differentiated gradients that ran agree with STADE C to 5e-11 or better, after the changes.

Each time in the tables below is the mean of two rounds.

### Loop kernels

| Kernel | Size | STADE C | Raising | Raising, changed kernels | Kernel differentiation | Array form (earlier job) |
|---|---|---|---|---|---|---|
| `mpnn_gather` | 1e5 nodes | 3.09 ms | 9.97 ms | 4.17 ms | does not compile | 4.77 ms |
| `mpnn_gather` | 1e6 nodes | 28.8 ms | out of memory | out of memory | does not compile | out of memory |
| `mg2d_poisson` | n = 511 | 2.60 ms | does not compile | 13.2 ms | 3.07 ms | 5.33 ms |
| `mg2d_poisson` | n = 1023 | 6.15 ms | does not compile | 35.6 ms | 9.12 ms | 8.18 ms |
| `mg2d_poisson` | n = 2047 | 21.0 ms | does not compile | 117 ms | 31.7 ms | 17.2 ms |

The changed kernels are these:

- **`mpnn_gather`:** the tuned port, with one thread for each edge. The direct port also raises.
- **`mg2d_poisson`:** two changes. They are necessary for a correct result.

### Dense kernels

| Kernel | Size | STADE C | Raising, constant block size | Array form (earlier job) |
|---|---|---|---|---|
| `mlp3` | 3M | 0.280 ms | 0.276 ms | 0.270 ms |
| `mlp3` | 13M | 0.625 ms | 0.561 ms | 0.553 ms |
| `mlp3` | 79M | 3.07 ms | out of memory | out of memory |
| `transformer_block` | d = 512 | 3.68 ms | 21.5 ms | 3.61 ms |
| `transformer_block` | d = 1024 | 22.1 ms | out of memory | 18.3 ms |
| `transformer_block` | d = 2048 | 66.8 ms | out of memory | out of memory |

With no change, raising stops at all six sizes with the `gpu.block_dim` error.
Both kernels raise with no change at small sizes (`RAISE_SMOKE_V100.json`). I do not know why the size matters.

### The constant block size

The change replaces `blockDim().x` with the number 256 in the thread index (form `fixedblock`).

### The second change of `mg2d_poisson`

1. With the constant block size only, `mg2d_poisson` compiles, but its gradient is wrong. No error appears. The relative error is 1.0.
2. The cause is the norm. The kernel adds squares into a one-element array with `CUDA.@atomic`. The raised program keeps only one term.
3. I moved this sum out of the kernels (form `hostsum`). The gradient is then correct.

A minimal case shows the defect (`raise_atomic_sum.jl`). On the V100, the sum of 1000 squares is 333.8. The raised program returns 1e-6.
Reactant 0.2.321 gave the same kind of result on the CPU backend. I did not report the defect to Reactant.

The atomic additions of the tuned `mpnn_gather` port give a correct result. Their index changes between threads. The index of the norm is fixed.

### Cost

| Kernel | Size | Peak XLA memory, raising | Peak XLA memory, kernel differentiation | STADE C, driver reading | Compile time |
|---|---|---|---|---|---|
| `mpnn_gather` | 1e5 nodes | 1581 MB (tuned) | - | 954 MB | 25 s |
| `mg2d_poisson` | n = 511 | 604 MB | 456 MB | 721 MB | 52 to 54 s |
| `mg2d_poisson` | n = 1023 | 2219 MB | 1822 MB | 788 MB | 52 s |
| `mg2d_poisson` | n = 2047 | 8873 MB | 7286 MB | 1057 MB | 52 to 53 s |
| `mlp3` | 3M | 907 MB | - | 753 MB | 21 s |
| `mlp3` | 13M | 3626 MB | - | 921 MB | 21 s |
| `transformer_block` | d = 512 | 2281 MB | - | 931 MB | 31 s |

The XLA peak and the driver reading are not the same measure.
At n = 511, the raised `mg2d_poisson` times have a large spread (interquartile range: 43 % of the median).

### Versions

Reactant 0.2.320, Enzyme.jl 0.13.220, CUDA.jl 6.4.1, GPUCompiler 2.10.1, Julia 1.11.9.
Reactant 0.2.320 does not accept CUDA.jl 6.5.
The job adds CUDA.jl 6.4.1 to a temporary copy of the `@reactant` environment. This lowers GPUArraysCore from 0.2.2 to 0.2.1 in the copy.
STADE C ran in the usual environment, with CUDA.jl 6.5.1.

## Correctness

- **Gradient:** each variant agrees with STADE C to 1.1e-10 or better. STADE C differs from its own first run by up to 3.8e-11.
- **CPU checks before the GPU runs:** direct ports to 1e-12, Reactant forms to 1.5e-12, store-free ports to 6e-16.
- **Central difference of STADE C:** 2.2e-6 or better, except `mpnn_gather` (6.7e-4 and 5.4e-5). The cause is the kinks of `relu`. On the CPU at 1e5 nodes, the error falls to 1.8e-6 when the step falls to 1e-9.
- **Outputs after the gradient:** STADE leaves the primal values in the output arrays. The `mg2d_poisson` port does not leave them in `u`, `f`, `r` and `t`. The tuned `mpnn_gather` port leaves `agg` at zero.

## What explains a part of the difference

I did not measure these causes one by one.

- The Enzyme ports use no cuBLAS. STADE uses cuBLAS `gemm!` for the matrix products of `transformer_block` and in the update step of `mpnn_gather`.
- STADE uses tiled kernels with shared memory for `mlp3`. The Enzyme ports run one serial inner loop in each thread.
- Enzyme adds each shared gradient entry with an atomic operation from many threads.

You can write Enzyme rules that call cuBLAS. I did not do this.

## Effort (lines without comments)

| Kernel | Kernel source for STADE | Enzyme direct | Enzyme store-free | Reactant array form |
|---|---|---|---|---|
| `mpnn_gather` | 40 | 66 | 55 | 9 |
| `mg2d_poisson` | 529 | 103 | - | 60 |
| `mlp3` | 24 | 28 | 18 | 6 |
| `transformer_block` | 105 | 117 | 102 | 23 |

The store-free port passed the CPU check and then failed to compile on the GPU once.
The Enzyme ports also share about 30 to 45 lines of launch code.
The counts of the direct port of `mpnn_gather` do not include the tuned and unrolled changes. The Reactant forms share `reactant_variant.jl`.

## Runs without a result

The job stops a process after 900 s. All cases in this table ran on the node `krakengpu1`.

| Job | Case | What happened |
|---|---|---|
| 2140449 | STADE C, `mg2d_poisson` n = 2047, round 2 | No output. Both rounds ran normally in job 2140593. |
| 2140625 | Enzyme direct, `mpnn_gather` 1e6, round 2 | Probably only too slow: round 1 took 870 s. |
| 2140717 | STADE C, `transformer_block` d = 2048, round 1 | No output. Round 2 ran, but its process took 396 s. |
| 2140717 | Store-free, `transformer_block` d = 2048, round 2 | No output. Round 1 ran, but its process took 462 s. |
| 2140717 | STADE C, `mpnn_gather` 1e6, round 1 | No output. Round 2 ran in 88 s. |

The stopped runs have no time and no memory reading. The tables use the other round.
In job 2140717, the two store-free cases at these sizes had no STADE gradient to compare with.
I ran both cases again (job 2140759) for that check. No run stopped in that job.

## Open points

- **Memory of the store-free port at d = 1024:** the driver reading is 14.4 GB, and STADE reads 1.8 GB. The CUDA.jl pool holds 0.7 GB. I do not know what holds the rest. At d = 2048 the same port reads 2.5 GB.
- **Runs that stopped responding:** some processes produced no result and the job stopped them after 900 s. Later runs of the same cases did not all repeat this. I do not know the cause. See the list in "Runs without a result".
- **Not done from the plan:** `fm_loss`, a new JAX run, Enzyme on the CPU, and profiles.
- A better port can be faster than my ports.

## How to run

```
julia make_job.jl OUT.json items=mlp3:bench_3M,mlp3:bench_13M variants=STADE_C,Enzyme_storefree
python3 ../contraction_gate/wrap_clean_ld.py OUT.json OUT_wrapped.json
python3 tables.py
julia --project=ENV raise_check.jl                                   # CPU check of the raised gradients
julia --project=ENV raise_atomic_sum.jl                              # the defect of the atomic sum
julia make_job.jl OUT.json items=mg2d_poisson:bench_n511 variants=STADE_C,raise.hostsum,kernelad.direct
```

The payload runs with the `gpu_v100` topology.

| Result file | Slurm job | Content |
|---|---|---|
| `LOOP_V100.json` | 2140449 | `mpnn_gather` and `mg2d_poisson`: STADE, Enzyme direct, Reactant |
| `DENSE_V100.json` | 2140532 | `mlp3` and `transformer_block`: STADE, Reactant |
| `EDENSE_V100.json` | 2140593 | `mlp3` and `transformer_block`: Enzyme direct |
| `DIAG_V100.json` | 2140625 | `mpnn_gather`: time of each step, tuned port |
| `UNR_V100.json` | 2140629 | `mpnn_gather`: unrolled port at 1e5. I cancelled the job after these runs. |
| `SF_V100.json` | 2140717 | Store-free ports |
| `SF3_V100.json` | 2140759 | Second run of the two largest cases, for the gradient check |
| `RAISE_SMOKE_V100.json` | 2140778 | Raising: all four kernels at small sizes, and the atomic sum |
| `RAISE_LOOP_V100.json` | 2140782 | Raising: `mpnn_gather` and `mg2d_poisson` |
| `RAISE_DENSE_V100.json` | 2140792 | Raising: `mlp3` and `transformer_block`, unchanged kernels |
| `RAISE_DENSE_FIXED_V100.json` | 2140793 | Raising: `mlp3` and `transformer_block`, constant block size |
