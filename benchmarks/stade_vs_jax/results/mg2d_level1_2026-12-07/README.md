# Level-1 kernels of the multigrid adjoint: micro-benchmark

Date: 2026-12-07. GPU: Tesla V100-PCIE-16GB (host krakengpu1), Float32. Time of one launch, median of 30 chains of 20 launches.
Jobs: L1M2 (Slurm 2113271), L1M3 (2113275), L1M4 (2113286), L1M5 (2113289), L1M6 (2113297), L1M7 (2113299). Job L1M1 did not run a kernel: I had sent an old copy of the script.
Each job ran a larger set of variants than the one before. L1M7 holds all variants. The tables below come from L1M7. The other jobs agree with it to 5 µs or better at n2047 (largest difference: 4.7 µs, a constant-size fold variant at 128 threads per block).
The kernels are copies of the generated kernels of the grid level 1 (script T for the scatter, script L for the gather and the residual, script M for the fold).

## Answer

The time of the reverse kernels depends on the place of one statement. The generated code reads the adjoint `x[p]`, stores 0 to `x[p]` at once, and then updates other arrays.
If the store of the 0 moves to the end of the kernel, the generated scatter kernel of script T takes 163 µs in place of 344 µs at n2047 (2.1 times faster).
The residual kernel of script L takes 88 µs in place of 209 µs (2.4 times faster). The results are the same: the largest error against the original kernel is 4e-8.
The cause on the hardware is not known (see "What the results do not show").

This also corrects an earlier statement. The 193 µs kernels of script L are the residual kernels, not gather kernels. The gather kernels take 99 µs in the solver and 97 µs alone.
The 70 µs of the JAX kernels is close to the memory limit of the GPU. The gather kernel can reach it (65 µs). The scatter and residual kernels are far from it because of the store order.

## What changes the time of the kernels

### Reverse sweep and residual kernels (µs per launch)

| Variant | n1023 | n2047 |
|---|---:|---:|
| Scatter kernel of the control T, as generated (6 atomic adds) | 91.4 | 344.1 |
| The same, zero store moved to the end | 44.3 | 162.9 |
| Residual kernel of L, as generated (1 atomic add) | 56.6 | 208.8 |
| The same, zero store moved to the end | 24.5 | 87.7 |
| Residual kernel, plain add in place of the atomic add | 60.6 | 218.4 |
| The same, zero store moved to the end | 24.4 | 87.8 |

### Gather kernel of L (µs per launch)

| Variant | n1023 | n2047 |
|---|---:|---:|
| As generated | 27.4 | 96.7 |
| The 4 nested tests of each contribution merged into one | 23.6 | 82.3 |
| As generated, with constant n1, ld1 and o1 | 18.4 | 64.7 |
| Hand kernel, compact tests, 1D launch | 19.1 | 65.5 |
| Hand kernel, compact tests, 2D launch | 18.7 | 64.8 |
| Floor: tb = tb + ub over all cells (same traffic) | 16.8 | 63.7 |

### Fold kernel of M (µs per launch)

| Variant | n1023 | n2047 |
|---|---:|---:|
| As generated | 95.7 | 376.8 |
| Merged tests | 86.9 | 327.9 |
| Constant n1, ld1 and o1 | 79.0 | 303.9 |
| Merged tests and constants | 77.5 | 298.9 |
| Hand kernel, compact tests, 1D launch | 29.7 | 107.9 |
| Hand kernel, compact tests, 2D launch, constants | 29.4 | 107.9 |

### Probes of the residual kernel (µs per launch)

| Variant | n1023 | n2047 |
|---|---:|---:|
| pa: read `ub`, read-modify-write `fb` | 17.5 | 64.2 |
| pb: read `ub`, write `ub` = 0 (no `fb`) | 8.8 | 45.1 |
| pc: write `ub` = 0 only | 8.6 | 29.0 |
| The residual kernel (read `ub`, write `ub` = 0, update `fb`), hand 2D | 55.6 | 202.3 |
| The same, but write 1 in place of 0 | 54.5 | 198.4 |
| The same, but write back the value that was read | 17.5 | 64.3 |
| The same, but write half of the value that was read | 24.4 | 89.6 |
| The same, `fb` updated first, `ub` = 0 stored last | 23.1 | 86.8 |
| Both loads before both stores | 45.4 | 163.8 |
| `fb` written, not read | 52.5 | 204.8 |
| Zero stored to a third array | 25.2 | 92.1 |
| `fb` at an offset of 0 or 16384 elements | 56.3 | 197.6 |
| Rows of n + 1 elements in place of ld = n + 2 | 46.3 | 173.6 |


## How to read the probes

- The residual kernel reads `ub[p]`, stores 0 to `ub[p]` and adds to `fb[p]`. It takes 202 µs. Each half alone takes 45 µs and 64 µs.
- The time does not change when `fb` has an offset, when the rows are aligned, when `fb` is only written, when the add is atomic or plain, or when the store is 1 in place of 0.
- The time falls to 87 µs when the update of `fb` comes first and the store to `ub` comes last. It falls to 64 µs when the kernel stores the value that it read.
- It is 92 µs when the zero goes to a third array. It is 164 µs when both loads come before both stores in the source.
- So the order of the store to the array just read decides the time. The mechanism is a hypothesis, not a measurement (see below).

## Estimates for the solver (measured later: see `results/mg2d_zero_last_2026-12-07`)

The solver test of 2026-12-07 gave a larger gain than these estimates: script T 14.23 -> 9.17 ms and script L 13.57 -> 10.02 ms at n2047. The patch moved the store in 59 kernels per script, not only in the types estimated here.


The estimates use the in-solver times of job MGP1 (n2047, per call) and the ratio of the isolated kernels.
- Script T: 21 scatter kernels at level 1 take 7.37 ms. With the ratio 163/344, they take about 3.5 ms. The gain is about 3.9 ms of 13.99 ms. The 3 kernels with 5 atomic adds were not tested alone.
- Script L: the 15 residual kernels take 2.90 ms. With the ratio 88/209, they take about 1.2 ms. The gain is about 1.7 ms of 13.32 ms.
- A sweep in L takes 97 + 88 = 185 µs (gather and residual, store at the end). A sweep in T with the store at the end takes 163 µs. A hand fold kernel takes 108 µs.
  So after the store order is fixed, level 6 gains little over the plain scatter. This follows from isolated kernels only.
- The JAX adjoint takes 6.90 ms of kernel time. The estimate for script T after the change is about 10.1 ms. The gap does not close.

## What the results do not show

- No solver run in this test (see the later test in `results/mg2d_zero_last_2026-12-07`). The gain in the solver is an estimate here. The kernels at the coarser levels, the prolongation reverse, the restriction reverse and the start kernel were not tested.
- The reason for the slow store order. A possible reason is that a store to an address that a load of the same thread still waits for blocks the later loads and atomic adds of that thread. I did not test this.
- A move of the store is correct only if no later statement of the thread reads or writes the same array. The 3 kernels that I changed satisfy this. I did not check a rule for all generated kernels.
- One GPU (V100). At n511 the arrays fit in the L2 cache and no variant changes the time by more than 1 µs.
- The fold kernel has the store inside the nested tests. A fold kernel with the store moved was not built. The hand fold kernel (108 µs) has one store of `ub` at the end.
- A variant without the test of the flat index in the gather kernel gives wrong results on the CPU stand-in (error 2 to 4 %). The test is the upper bound of the row index. I removed this variant.

## Checks

- Every variant ran on a CPU stand-in of CUDA before the jobs. The gather variants agree with a Float64 reference to 3e-8. The fold, residual and scatter variants agree with the generated kernel (largest error 4e-8 on the V100).
- Sabotage: a merged test with `|` in place of `&` fails the check in the 5 merged variants. A hand residual variant without the zero store fails (error 3.4). A scatter variant without the zero store fails (error 3.05).
- At n2047 the quartiles of the 30 chains are within 0.3 µs of the median for the generated kernels.

## Files

| File | Content |
|---|---|
| `L1M1_result.json` | The failed job (old script). |
| `L1M2_result.json` to `L1M7_result.json` | The results of the jobs. |
| `gather_micro_l1_L1M7.jl` | The script of job L1M7 (the generated kernels and all variants). |
| `tables.md` | The tables above, written from `L1M7_result.json`. |
| `../../tools/gather_micro/` | `driver_l1.jl`, `build_l1.py`, `report_l1.py`, `mock_cuda.jl`. |
