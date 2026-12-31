# Cluster test tools

These tools run the tests that are too long for one core, and the check that needs a real GPU.

| File | Purpose |
|---|---|
| `suite_job.py` | Builds the job for the full CPU test suite. |
| `gpu_job.py` | Builds the job that compiles and runs random kernels on one GPU. |
| `gpu_parent.jl`, `gpu_child.jl` | The code of the GPU job. |
| `report.py` | Reads the result of either job. |

## Requirements

- Python 3 and Git, on the machine that builds the job.
- Julia on the node. The suite job needs `JSON3` in the default environment.
- For the GPU job, `CUDA` in the default environment and one CUDA GPU.

## Submit a job

Each builder writes a JSON payload for the job relay: `{"input": {"_script": ..., "_topology": ...}}`. The builder sets the topology: `cpu_parallel_rome` or `gpu_v100`.

Without the relay, add `--script`. The builder then writes the Julia script itself. Run it with `julia job.jl` on a node. The last line of its output is the result.

Write the job file outside `src`, `test` and `claude`.

## Full suite

```
python3 test/cluster/suite_job.py /tmp/suite.json
python3 test/cluster/report.py result.json
```

The job takes about two hours on a node with 64 cores or more. Each run leaves its logs under `$WORK/stade_rome`. Delete old folders there from time to time.

- `--tasks NAME,NAME` runs some tasks only.
- `--base REF` sets the commit that the `dump_identity` task compares the generated GPU text with. The default is `HEAD`. A difference is not a failure.
- `validate_zerotrip` has 18 checks in a known gap. It prints them as `NOT OK` and passes.
- The job runs `validate_contraction`, `validate_adjoint_contraction` and `validate_jacc_contraction` in slices. `suite_job.py` holds the number of sabotage cases of each file. When you add a case, raise that number. If you do not, the new case does not run.

## GPU random kernels

The CPU stand-in of the tests does not compile kernels. This job does. Run it after a change to the GPU code.

```
python3 test/cluster/gpu_job.py /tmp/gpu.json --control-ref 2eed283 --control-filter row_sum
python3 test/cluster/report.py result.json
```

- `--seeds FIRST:LAST` sets the seeds. The default is `100001:100840`.
- `--list S1,S2` runs these seeds only.
- `--control-ref REF` also runs an old `STADE.jl` that has a known defect. The report must show failures for it. Commit `2eed283` gives wrong values for the row sums.
- Set `RK_DRY=1` to test the harness without a GPU. The CPU stand-in then replaces CUDA, and no kernel is compiled. The stand-in runs one thread at a time, so the control above shows no failure.

A result `shared_primal`, `nonfinite` or `refused` is not a failure. A seed with the status `primal_error` is skipped: the random kernel itself fails on the inputs of the job.

The job stops starting seeds when `--budget` is near. The report shows the seeds done and the seeds asked. Run the remaining seeds with `--seeds`.

A seed gives a different kernel on a different Julia version.
