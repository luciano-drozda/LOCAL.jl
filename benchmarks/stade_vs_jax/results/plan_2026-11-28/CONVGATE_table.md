| convolution | sizes of the parity runs | largest error against the CPU | size of the timed run | gather off (us) | gather on (us) | on / off |
|---|---|---:|---|---:|---:|---:|
| 3 x 3, two layers (clamped) | 11x3x5x4, 33x5x20x24 | 8.5e-14 | 128x3x32x32 | 204 | 169 | 0.83 |
| 3 x 3, two segments (skip) | 10x5x9x4, 34x20x12x24 | 4.1e-14 | 128x32x16x16 | 219 | 174 | 0.79 |
| 3 x 3, weights [oc][ky][kx][ci] | 9x3x5, 33x20x24 | 3.0e-14 | 128x32x32 | 159 | 143 | 0.90 |
| 3 x 3, weights [oc][ci][kx][ky] | 9x3x5, 33x20x24 | 3.1e-14 | 128x32x32 | 159 | 140 | 0.88 |
| 5 x 5 (clamped) | 9x3x5, 33x17x24 | 3.1e-14 | 128x16x32 | 213 | 171 | 0.80 |
| 7 x 7, two segments | 10x3x5x4, 34x20x12x24 | 1.0e-13 | 64x16x16x32 | 315 | 266 | 0.84 |
| 3 x 3, stride 2, no padding | 7x3x5, 31x20x24 | 2.4e-14 | 64x32x32 | 55 | 48 | 0.88 |
