# Pan setting, seeds [0]

Grid mean over light ['1', '3', '10', '30', '100'] x speed ['0', '8', '16', '24', '32'] (test split, Poisson noise). mean +- std over seeds.

| run | mAP@50 | PSNR (dB) | code (seed 0) |
|---|---|---|---|
| burst4 | 0.306 +- 0.000 | 32.05 +- 0.00 | `-` |
| single_4 | 0.302 +- 0.000 | 31.45 +- 0.00 | `0000001111000000` |
| temporal_rec | 0.297 +- 0.000 | 31.29 +- 0.00 | `0000011111100000` |
| pixel_det | 0.291 +- 0.000 | 27.83 +- 0.00 | `0000001111100000 (uniform over tile)` |
| single_2 | 0.283 +- 0.000 | 30.80 +- 0.00 | `0000000110000000` |
| temporal_det | 0.268 +- 0.000 | 27.22 +- 0.00 | `0000000111100000` |
| pixel_rec | 0.268 +- 0.000 | 30.75 +- 0.00 | `0000011111100000 (uniform over tile)` |
| single_8 | 0.261 +- 0.000 | 30.48 +- 0.00 | `0000111111110000` |
| flutter | 0.225 +- 0.000 | 29.23 +- 0.00 | `0010011011111110` |
| long | 0.212 +- 0.000 | 29.67 +- 0.00 | `1111111111111111` |
| short | 0.208 +- 0.000 | 28.29 +- 0.00 | `0000000100000000` |

Best run per cell (rows light, cols speed ['0', '8', '16', '24', '32']):

| light | v=0 | v=8 | v=16 | v=24 | v=32 |
|---|---|---|---|---|---|
| 1 | long 0.22 | pixel_det 0.16 | pixel_det 0.12 | burst4 0.09 | burst4 0.09 |
| 3 | long 0.37 | single_8 0.26 | temporal_rec 0.22 | temporal_det 0.19 | burst4 0.17 |
| 10 | burst4 0.55 | burst4 0.45 | single_4 0.35 | single_4 0.30 | single_2 0.24 |
| 30 | burst4 0.65 | temporal_rec 0.56 | single_4 0.48 | single_2 0.44 | single_2 0.42 |
| 100 | temporal_rec 0.71 | pixel_det 0.64 | single_2 0.58 | single_2 0.54 | single_2 0.50 |
