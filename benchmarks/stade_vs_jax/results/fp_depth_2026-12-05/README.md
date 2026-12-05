# Fixed-point reverse: loop bound assigned in the solve body, and a nest deeper than 2

Date: 2026-12-05. STADE v0.8.26 (refusal of an assigned bound) and v0.8.27 (depth limit 4). Device: Tesla V100-PCIE-16GB on node krakengpu1.

## Probes (before any change)

- `probe_bound_kernels.jl` has 10 kernels: 8 with a loop bound that the solve body assigns, and 2 controls.
- On STADE v0.8.25, the 6 of these 8 kernels that the depth rule let through (depth 2 or less) raised `BoundsError` in `initstacks`. This includes a bound assigned once (`m = n + 0`). The other 2 (depth 3) were refused by the old depth rule before they could run. The v0.8.26 commit message says "12 kernels, 7 of 9". That count is wrong. This note has the right one.
- The controls work: a bound assigned before the solve loop, and a bound assigned in a loop that encloses the solve loop.
- The unrolled reverse of the same kernels works.
- Cause: the one-slot rewrite replaces every trip count of the cap. The prefix tables of a tier-B bound get size 1. The sizing loop still writes one entry for each iteration.
- Action: v0.8.26 refuses the shape. The log gives the reason. The repair is not done. A value table read at the slot is correct only for a bound that does not depend on the iteration. The GPU ingest does not parse tier-B tables.

- `probe_depth_kernels.jl` has the depth probes. With the limit lifted in a scratch copy, nests of depth 3, 4 and 5 agree with the unrolled adjoint (1e-16 to 1e-14) and with finite differences (1e-9). The probes include sibling loops, a Jacobi loop, a fused `div`/`mod` loop, a nest in a time loop, a nest in a branch and a zero-trip middle loop.

## Device runs

Job FPD1 (Slurm 2112080) and FPD2 (Slurm 2112083). Each ran in 811 s. Driver: `cluster/fp_device_driver.jl`. Builder: `tools/build_fp_device_job.py`.

| Job | Adjoint checks | HVP checks | Result |
|---|---|---|---|
| FPD1 | 216 | 264 | all ok |
| FPD2 | 240 | 288 | all ok, and every converged case changed at least 15 elements |

FPD2 ran 12 kernels (the corpus kernels `fp_gauss_seidel`, `fp_gs_levels3`, `fp_gs_levels4`, and 9 generated shapes of depth 3 and 4) with CUDA and with JACC, in four regimes (converged, zero, cap, nocap). The device result equals the CPU fixed-point result to 3.8e-16 or less in the converged, zero and nocap regimes. The cap regime raises on the CPU and on the device, as designed.

## Limits

- Only 12 kernels ran on the device. The CPU stand-ins ran all of them.
- Float64 only (config A). The data are small (n = 6).
- A bound assigned in the solve body is refused. It is not repaired.
- A depth above 4 is refused. A depth-5 probe passed on the CPU only.
- The zero-trip suite (`validate_zerotrip.jl`) was run before the depth change. It reports 18 failures in baseline generation for six kernels with no solve loop. I did not run it again after the depth change and I did not run it on the earlier commit.
