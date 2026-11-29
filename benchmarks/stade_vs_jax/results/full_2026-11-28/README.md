# Full benchmark of 2026-11-28

> **Correction of 2026-11-29 (JAX time).** The JAX time phase of FULLT4 differentiated the unread output buffers of the case files. The JAX adjoint wrote extra zero gradients. Job MEMV3 (`../memory_2026-11-29/MEMV3.md`) ran the JAX time phase again without them. With the new JAX times and the STADE times of FULLT4, the geometric-mean gaps are 0.52 (primal), 0.83 (adjoint, C) and 0.65 (adjoint, best of C and A). STADE is slower than JAX in 18 of 41 adjoint cases with C and in 11 with best. About 2 % of the change is noise between jobs. The STADE time phase was not run again, and the STADE adjoint may do extra work for the same unread buffers (answered in `../zfill_2026-11-29/ZFILL.md`: it does, and it costs 13 to 19 % of the config A adjoint time in heat3d_step and burgers2d_step). euler2d_step at 16e6 has no time-phase value (out of memory again); the diag phase gives a gap of 0.35 (primal) and 0.52 (adjoint, C). The time figures below are those of the first protocol.

> **Correction of 2026-11-29 (memory only).** The JAX memory readings of the job FULLM2 (and of FULLM1) held unread output buffers on the device. This made the JAX memory too high, and so the gaps too favourable to STADE. A second job (`../memory_2026-11-29/`) measured all 42 cases again with the corrected JAX script. The new gaps over the 42 cases (geometric mean) are: primal 0.54 (JAX peak) and 0.70 (resident footprint), adjoint 0.64 and 0.75. Against the JAX peak, STADE uses less in 38 of 42 primal cases (4 ties) and in 29 of 42 adjoint cases (4 ties, 9 cases with more). Against the resident footprint it uses more in 3 primal cases and in 14 adjoint cases. The statement "STADE never uses more memory than JAX" is false. The STADE readings and all time results of this folder do not change. See `../memory_2026-11-29/MEMORY_V2.md`.

This folder repeats the time phase and the memory phase of the full benchmark on the current STADE code (commit 3f49053fe, v0.6.48, code generator of v0.6.46). Since `../full_2026-11-27/` (STADE v0.6.39) the generator has one more change: the warp-uniform launch fields of v0.6.46 (`../experiments_2026-11-28/`).

| Job | Slurm | Phases | Files |
|---|---|---|---|
| FULLT4 | 2102513 | `time` (STADE C and A, JAX): 70 runs, 44.6 min, krakengpu1 | `FULLT4_time.json`, `plan_time.tsv`, `versions_time.json` |
| FULLM2 | 2102518 | `mem_primal`, `mem_adjoint`: 126 runs, 54.2 min, krakengpu1 | `FULLM2_mem.json`, `plan_mem.tsv`, `versions_mem.json` |

Both jobs ran the kit with hash 09c8537385ddddda. All 196 runs ended with exit 0, and the report has 0 failed checks and 8 notes (six G6 notes for the JAX allocator granularity on the 1e5 cases, two notes for the JAX out-of-memory at euler2d_step 16e6).

`DISCUSSION.md` interprets the results. It is the text of `../full_2026-11-27/DISCUSSION.md` with every figure recomputed from this folder's `rows.json` (`tools/discussion_stats.py`), a new description of the v0.6.46 rule in section 4.6, and a FULLT4 against FULLT3 comparison in sections 2 and 4.6. `REPORT.md` and `rows.json` come from both jobs. Rebuild them with:

```bash
python3 cluster/report.py --results results/full_2026-11-28/FULLT4_time.json --results results/full_2026-11-28/FULLM2_mem.json --out OUTDIR
```

`tools/discussion_stats.py results/full_2026-11-28/rows.json` recomputes the statistics quoted in `DISCUSSION.md`.

## Main results against `../full_2026-11-27/`

- **Memory.** The STADE readings of FULLM2 equal those of FULLM1 in all 42 cases. The one JAX reading that moved is a driver peak (swe2d_step 16e6 adjoint, 0.03 %). The memory gaps stay at 0.47 (primal) and 0.59 (adjoint). **[Superseded: see the correction at the top of this file.]**
- **Time.** The geometric-mean gaps are 0.53 for the primal, 0.79 for the adjoint with C and 0.62 for the best of C and A (0.53, 0.79 and 0.62 in FULLT3). STADE is faster in 35 of 41 primal cases (34 in FULLT3) and 24 of 41 adjoint cases with C (24).
- **STADE against STADE (FULLT4 over FULLT3).** The nine kernels with the same generated script differ by a median of 0.2 to 0.5 % per case. The geometric mean over all 41 cases is 0.998 (primal) and 1.000 (adjoint C). The mlp3 adjoint is 1.1 to 2.1 % faster at 3M and 13M (the v0.6.46 rule). The other four kernels whose script changed (mlp3_push, mpnn_gather, transformer_block, unet2) differ by less than 0.5 % in the adjoint.
- **mlp3 against the code before the gate (FULLT1).** The adjoint with C is -0.1 %, -0.1 % and +0.8 % at 3M, 13M and 79M. FULLT3 had +2.1 %, +1.1 % and +0.7 %.
- **Two cases near +3 % against FULLT1** (ufv_scatter_step 4e6 +2.8 %, ufv_gather_step 1e5 +3.3 %; FULLT3 +3.1 % and +3.8 %). Job SCAT3 (alternating order in one job, five runs each) gives +0.5 % and +3.1 %. The first was a difference between jobs, and the second is real and small (two microseconds of a 66 microsecond call).
- **GPU corpus.** CORP4 (v0.6.46) gave 648 of 656: four `clamped_sumsq` checks were VACUOUS (an unseeded draw with no positive input), a validator gap that v0.6.49 fixes. CORP5 (v0.6.49) gave 652 of 656 with `idm_dup_write`, the documented counter-example, as the only failing kernel. Details are in `../corpus_2026-11-27/README.md`.
