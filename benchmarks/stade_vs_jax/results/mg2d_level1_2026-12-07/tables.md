# Tables of job L1M7 (generated from L1M7_result.json)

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
