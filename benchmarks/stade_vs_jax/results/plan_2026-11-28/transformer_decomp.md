| group | STADE C (us) | STADE A (us) | JAX (us) |
|---|---:|---:|---:|
| kernel sum | 24152 | 22629 | 18062 |
| dense products, once each | 13309 | 13235 | 12892 |
| dense product again (A3) | 1739 | 1746 | - |
| forward w2 product (F6) | 1407 | 0 | - |
| attention products, once each | 3625 | 3622 | 2738 |
| attention-type products again (A8, A11) | 1243 | 1237 | - |
| zero-fills of the three repeats | 204 | 204 | - |
| other kernels | 2626 | 2585 | 2431 |
