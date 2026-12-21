# Stage 2 precision equivalence

Rule: a bridge is EQUIVALENT only if, for pom top1, pom top5 and iso nn_jaccard (wproc k=256, candidate minus reference at the reference's best layers) on both tables (struct s1..s4, namefam20 s0..s19), both the hierarchical and the molecule-cluster 95% CI lie inside [-0.02, +0.02].

## Summary

- `q1p5b_bf16_mean` vs `base_A_mean`: EQUIVALENT (worst CI bound 0.0075)
- `q1p5b_4bit_mean` vs `base_A_mean`: pending (missing per-query files)
- `q3b_4bit_mean` vs `q3b_bf16_mean`: pending (missing per-query files)

## q1p5b_bf16_mean vs base_A_mean: EQUIVALENT

Reference best layers: pom 5, iso 8. Worst absolute CI bound 0.0075.

### Per-layer cosine (mean over molecules)

| layer | cosine | note |
|---|---|---|
| 0 | 1.000000 |  |
| 1 | 0.999832 |  |
| 2 | 0.999886 |  |
| 3 | 0.999906 |  |
| 4 | 0.999914 |  |
| 5 | 0.999914 | pom best |
| 6 | 0.999913 |  |
| 7 | 0.999926 |  |
| 8 | 0.999932 | iso best |
| 9 | 0.999938 |  |
| 10 | 0.999949 |  |
| 11 | 0.999945 |  |
| 12 | 0.999952 |  |
| 13 | 0.999954 |  |
| 14 | 0.999956 |  |
| 15 | 0.999957 |  |
| 16 | 0.999961 |  |
| 17 | 0.999960 |  |
| 18 | 0.999960 |  |
| 19 | 0.999963 |  |
| 20 | 0.999960 |  |
| 21 | 0.999960 |  |
| 22 | 0.999961 |  |
| 23 | 0.999964 |  |
| 24 | 0.999961 |  |
| 25 | 0.999966 |  |
| 26 | 0.999964 |  |
| 27 | 0.999970 |  |
| 28 | 0.999901 |  |

min cosine 0.999832 at layer 1.

### Delta table (wproc, candidate minus reference)

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | -0.0020 | [-0.0075, +0.0033] | [-0.0054, +0.0013] | 1/4 |
| pom | top1 | namefam20 | -0.0015 | [-0.0030, -0.0000] | [-0.0026, -0.0002] | 3/20 |
| pom | top5 | struct | +0.0013 | [-0.0035, +0.0063] | [-0.0027, +0.0051] | 2/4 |
| pom | top5 | namefam20 | -0.0016 | [-0.0034, +0.0004] | [-0.0030, -0.0000] | 4/20 |
| iso | nn_jaccard | struct | -0.0004 | [-0.0030, +0.0023] | [-0.0024, +0.0014] | 1/4 |
| iso | nn_jaccard | namefam20 | +0.0006 | [-0.0003, +0.0015] | [-0.0002, +0.0014] | 12/20 |

### Information only: ridge letters_name+candidate vs letters_name+reference (not part of the verdict)

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | +0.0000 | [-0.0028, +0.0025] | [-0.0023, +0.0025] | 2/4 |
| pom | top1 | namefam20 | -0.0003 | [-0.0015, +0.0008] | [-0.0012, +0.0006] | 4/20 |
| pom | top5 | struct | +0.0008 | [-0.0025, +0.0038] | [-0.0020, +0.0035] | 2/4 |
| pom | top5 | namefam20 | +0.0001 | [-0.0012, +0.0014] | [-0.0008, +0.0012] | 10/20 |

