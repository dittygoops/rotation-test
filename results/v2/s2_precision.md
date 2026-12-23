# Stage 2 precision equivalence

Rule: a bridge is EQUIVALENT only if, for pom top1, pom top5 and iso nn_jaccard (wproc k=256, candidate minus reference at the reference's best layers) on both tables (struct s1..s4, namefam20 s0..s19), both the hierarchical and the molecule-cluster 95% CI lie inside [-0.02, +0.02].

## Summary

- `q1p5b_bf16_mean` vs `base_A_mean`: EQUIVALENT (worst CI bound 0.0075)
- `q1p5b_4bit_mean` vs `base_A_mean`: EQUIVALENT (worst CI bound 0.0174)
- `q3b_4bit_mean` vs `q3b_bf16_mean`: EQUIVALENT (worst CI bound 0.0189)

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
| pom | top1 | namefam20 | -0.0015 | [-0.0030, -0.00005] | [-0.0026, -0.0002] | 3/20 |
| pom | top5 | struct | +0.0013 | [-0.0035, +0.0063] | [-0.0027, +0.0051] | 2/4 |
| pom | top5 | namefam20 | -0.0016 | [-0.0034, +0.0004] | [-0.0030, -0.00003] | 4/20 |
| iso | nn_jaccard | struct | -0.0004 | [-0.0030, +0.0023] | [-0.0024, +0.0014] | 1/4 |
| iso | nn_jaccard | namefam20 | +0.0006 | [-0.0003, +0.0015] | [-0.0002, +0.0014] | 12/20 |

### Information only: remaining metrics at the reference's layers (not part of the verdict)

Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons.

Same layers and columns as the delta table above, for the metrics the verdict does not use. No equivalence margin is applied to these rows (the +/-0.02 margin was set for pom top1, pom top5 and iso nn_jaccard only); they do not change the verdict. Mean is raw candidate minus reference; rank_pct: lower is better, so a negative mean favours the candidate. n_better counts splits where the candidate is better (lower for rank_pct).

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | rank_pct | struct | +0.0001 | [-0.0001, +0.0004] | [-0.00004, +0.0003] | 2/4 |
| pom | rank_pct | namefam20 | +0.0001 | [-0.0001, +0.0002] | [-0.00004, +0.0002] | 6/20 |
| pom | nn_jaccard | struct | -0.0016 | [-0.0063, +0.0030] | [-0.0047, +0.0013] | 1/4 |
| pom | nn_jaccard | namefam20 | -0.0008 | [-0.0021, +0.0006] | [-0.0019, +0.0004] | 6/20 |
| iso | top1 | struct | -0.0003 | [-0.0025, +0.0018] | [-0.0018, +0.0015] | 1/4 |
| iso | top1 | namefam20 | +0.0004 | [-0.0004, +0.0012] | [-0.0003, +0.0010] | 9/20 |
| iso | top5 | struct | -0.0005 | [-0.0045, +0.0038] | [-0.0034, +0.0022] | 2/4 |
| iso | top5 | namefam20 | -0.0000 | [-0.0016, +0.0014] | [-0.0012, +0.0011] | 7/20 |
| iso | rank_pct | struct | -0.0000 | [-0.0004, +0.0003] | [-0.0003, +0.0002] | 2/4 |
| iso | rank_pct | namefam20 | +0.0001 | [-0.0001, +0.0003] | [-0.0002, +0.0004] | 9/20 |

No descriptive row shows a reliable difference.

### Information only: ridge letters_name+candidate vs letters_name+reference (not part of the verdict)

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | +0.0000 | [-0.0028, +0.0025] | [-0.0023, +0.0025] | 2/4 |
| pom | top1 | namefam20 | -0.0003 | [-0.0015, +0.0008] | [-0.0012, +0.0006] | 4/20 |
| pom | top5 | struct | +0.0008 | [-0.0025, +0.0038] | [-0.0020, +0.0035] | 2/4 |
| pom | top5 | namefam20 | +0.0001 | [-0.0012, +0.0014] | [-0.0008, +0.0012] | 10/20 |

### Information only: each side at its own chosen layers (not part of the pre-registered verdict)

Candidate `q1p5b_bf16_mean` chose pom 5, iso 8; reference `base_A_mean` chose pom 5, iso 8. Same delta rows (wproc k=256, candidate minus reference) but each side at the layers it selects for itself on struct_s0, as the ladder rows are evaluated. The EQUIVALENT / NOT EQUIVALENT verdict above is unchanged by this table.

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | -0.0020 | [-0.0075, +0.0033] | [-0.0054, +0.0013] | 1/4 |
| pom | top1 | namefam20 | -0.0015 | [-0.0030, -0.00005] | [-0.0026, -0.0002] | 3/20 |
| pom | top5 | struct | +0.0013 | [-0.0035, +0.0063] | [-0.0027, +0.0051] | 2/4 |
| pom | top5 | namefam20 | -0.0016 | [-0.0034, +0.0004] | [-0.0030, -0.00003] | 4/20 |
| iso | nn_jaccard | struct | -0.0004 | [-0.0030, +0.0023] | [-0.0024, +0.0014] | 1/4 |
| iso | nn_jaccard | namefam20 | +0.0006 | [-0.0003, +0.0015] | [-0.0002, +0.0014] | 12/20 |

## q1p5b_4bit_mean vs base_A_mean: EQUIVALENT

Reference best layers: pom 5, iso 8. Worst absolute CI bound 0.0174.

### Per-layer cosine (mean over molecules)

| layer | cosine | note |
|---|---|---|
| 0 | 0.996913 |  |
| 1 | 0.992886 |  |
| 2 | 0.991997 |  |
| 3 | 0.988230 |  |
| 4 | 0.987560 |  |
| 5 | 0.985999 | pom best |
| 6 | 0.984172 |  |
| 7 | 0.985823 |  |
| 8 | 0.986519 | iso best |
| 9 | 0.987072 |  |
| 10 | 0.988976 |  |
| 11 | 0.987620 |  |
| 12 | 0.988647 |  |
| 13 | 0.989444 |  |
| 14 | 0.989924 |  |
| 15 | 0.990193 |  |
| 16 | 0.991129 |  |
| 17 | 0.990578 |  |
| 18 | 0.990050 |  |
| 19 | 0.990783 |  |
| 20 | 0.989625 |  |
| 21 | 0.988930 |  |
| 22 | 0.988844 |  |
| 23 | 0.989280 |  |
| 24 | 0.988256 |  |
| 25 | 0.989402 |  |
| 26 | 0.988727 |  |
| 27 | 0.990317 |  |
| 28 | 0.985201 |  |

min cosine 0.984172 at layer 6.

### Delta table (wproc, candidate minus reference)

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | -0.0033 | [-0.0174, +0.0131] | [-0.0112, +0.0047] | 1/4 |
| pom | top1 | namefam20 | +0.0019 | [-0.0022, +0.0060] | [-0.0033, +0.0070] | 13/20 |
| pom | top5 | struct | +0.0005 | [-0.0078, +0.0091] | [-0.0078, +0.0090] | 2/4 |
| pom | top5 | namefam20 | +0.0024 | [-0.0029, +0.0080] | [-0.0040, +0.0089] | 8/20 |
| iso | nn_jaccard | struct | -0.0002 | [-0.0059, +0.0052] | [-0.0054, +0.0050] | 3/4 |
| iso | nn_jaccard | namefam20 | +0.0010 | [-0.0019, +0.0039] | [-0.0026, +0.0048] | 13/20 |

### Information only: remaining metrics at the reference's layers (not part of the verdict)

Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons.

Same layers and columns as the delta table above, for the metrics the verdict does not use. No equivalence margin is applied to these rows (the +/-0.02 margin was set for pom top1, pom top5 and iso nn_jaccard only); they do not change the verdict. Mean is raw candidate minus reference; rank_pct: lower is better, so a negative mean favours the candidate. n_better counts splits where the candidate is better (lower for rank_pct).

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | rank_pct | struct | -0.0002 | [-0.0015, +0.0012] | [-0.0011, +0.0008] | 2/4 |
| pom | rank_pct | namefam20 | +0.0029 | [+0.0020, +0.0038] | [+0.0017, +0.0042] | 1/20 |
| pom | nn_jaccard | struct | -0.0033 | [-0.0162, +0.0121] | [-0.0100, +0.0037] | 1/4 |
| pom | nn_jaccard | namefam20 | -0.0002 | [-0.0042, +0.0036] | [-0.0047, +0.0043] | 11/20 |
| iso | top1 | struct | +0.0008 | [-0.0043, +0.0060] | [-0.0041, +0.0058] | 2/4 |
| iso | top1 | namefam20 | -0.0010 | [-0.0029, +0.0012] | [-0.0039, +0.0020] | 7/20 |
| iso | top5 | struct | -0.0005 | [-0.0091, +0.0076] | [-0.0083, +0.0071] | 1/4 |
| iso | top5 | namefam20 | -0.0042 | [-0.0074, -0.0007] | [-0.0093, +0.0009] | 4/20 |
| iso | rank_pct | struct | +0.0004 | [-0.0021, +0.0027] | [-0.0020, +0.0027] | 2/4 |
| iso | rank_pct | namefam20 | +0.0018 | [+0.0002, +0.0033] | [-0.0011, +0.0046] | 5/20 |

Descriptive rows whose two-CI verdict is not "no reliable difference": pom rank_pct namefam20 (mean +0.0029, reference better).

### Information only: ridge letters_name+candidate vs letters_name+reference (not part of the verdict)

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | +0.0010 | [-0.0063, +0.0078] | [-0.0052, +0.0072] | 2/4 |
| pom | top1 | namefam20 | -0.0010 | [-0.0046, +0.0030] | [-0.0040, +0.0021] | 8/20 |
| pom | top5 | struct | -0.0081 | [-0.0190, +0.0020] | [-0.0143, -0.0022] | 1/4 |
| pom | top5 | namefam20 | -0.0008 | [-0.0042, +0.0029] | [-0.0044, +0.0032] | 8/20 |

### Information only: each side at its own chosen layers (not part of the pre-registered verdict)

Candidate `q1p5b_4bit_mean` chose pom 5, iso 5; reference `base_A_mean` chose pom 5, iso 8. Same delta rows (wproc k=256, candidate minus reference) but each side at the layers it selects for itself on struct_s0, as the ladder rows are evaluated. The EQUIVALENT / NOT EQUIVALENT verdict above is unchanged by this table.

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | -0.0033 | [-0.0174, +0.0131] | [-0.0112, +0.0047] | 1/4 |
| pom | top1 | namefam20 | +0.0019 | [-0.0022, +0.0060] | [-0.0033, +0.0070] | 13/20 |
| pom | top5 | struct | +0.0005 | [-0.0078, +0.0091] | [-0.0078, +0.0090] | 2/4 |
| pom | top5 | namefam20 | +0.0024 | [-0.0029, +0.0080] | [-0.0040, +0.0089] | 8/20 |
| iso | nn_jaccard | struct | -0.0011 | [-0.0125, +0.0105] | [-0.0081, +0.0063] | 2/4 |
| iso | nn_jaccard | namefam20 | +0.0038 | [-0.00004, +0.0080] | [-0.0022, +0.0101] | 16/20 |

## q3b_4bit_mean vs q3b_bf16_mean: EQUIVALENT

Reference best layers: pom 10, iso 14. Worst absolute CI bound 0.0189.

### Per-layer cosine (mean over molecules)

| layer | cosine | note |
|---|---|---|
| 0 | 0.996995 |  |
| 1 | 0.995230 |  |
| 2 | 0.989774 |  |
| 3 | 0.986546 |  |
| 4 | 0.985821 |  |
| 5 | 0.986716 |  |
| 6 | 0.985296 |  |
| 7 | 0.985222 |  |
| 8 | 0.985258 |  |
| 9 | 0.983267 |  |
| 10 | 0.981821 | pom best |
| 11 | 0.982626 |  |
| 12 | 0.984111 |  |
| 13 | 0.985275 |  |
| 14 | 0.986342 | iso best |
| 15 | 0.986760 |  |
| 16 | 0.987365 |  |
| 17 | 0.989016 |  |
| 18 | 0.988612 |  |
| 19 | 0.989587 |  |
| 20 | 0.989330 |  |
| 21 | 0.990394 |  |
| 22 | 0.990152 |  |
| 23 | 0.989351 |  |
| 24 | 0.989359 |  |
| 25 | 0.989637 |  |
| 26 | 0.989864 |  |
| 27 | 0.991098 |  |
| 28 | 0.990526 |  |
| 29 | 0.990405 |  |
| 30 | 0.990701 |  |
| 31 | 0.991205 |  |
| 32 | 0.990512 |  |
| 33 | 0.986516 |  |
| 34 | 0.987741 |  |
| 35 | 0.988125 |  |
| 36 | 0.980967 |  |

min cosine 0.980967 at layer 36.

### Delta table (wproc, candidate minus reference)

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | -0.0068 | [-0.0189, +0.0045] | [-0.0158, +0.0024] | 1/4 |
| pom | top1 | namefam20 | +0.0017 | [-0.0029, +0.0061] | [-0.0036, +0.0069] | 12/20 |
| pom | top5 | struct | -0.0013 | [-0.0113, +0.0090] | [-0.0097, +0.0073] | 2/4 |
| pom | top5 | namefam20 | -0.0036 | [-0.0092, +0.0021] | [-0.0096, +0.0029] | 7/20 |
| iso | nn_jaccard | struct | +0.0030 | [-0.0041, +0.0094] | [-0.0018, +0.0080] | 3/4 |
| iso | nn_jaccard | namefam20 | -0.0021 | [-0.0050, +0.0011] | [-0.0059, +0.0015] | 6/20 |

### Information only: remaining metrics at the reference's layers (not part of the verdict)

Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons.

Same layers and columns as the delta table above, for the metrics the verdict does not use. No equivalence margin is applied to these rows (the +/-0.02 margin was set for pom top1, pom top5 and iso nn_jaccard only); they do not change the verdict. Mean is raw candidate minus reference; rank_pct: lower is better, so a negative mean favours the candidate. n_better counts splits where the candidate is better (lower for rank_pct).

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | rank_pct | struct | -0.0001 | [-0.0010, +0.0008] | [-0.0010, +0.0007] | 2/4 |
| pom | rank_pct | namefam20 | +0.0005 | [-0.0002, +0.0012] | [-0.0008, +0.0018] | 7/20 |
| pom | nn_jaccard | struct | -0.0055 | [-0.0160, +0.0047] | [-0.0133, +0.0026] | 2/4 |
| pom | nn_jaccard | namefam20 | +0.0020 | [-0.0028, +0.0067] | [-0.0028, +0.0065] | 12/20 |
| iso | top1 | struct | +0.0038 | [-0.0018, +0.0088] | [-0.0005, +0.0081] | 3/4 |
| iso | top1 | namefam20 | +0.0008 | [-0.0015, +0.0035] | [-0.0019, +0.0036] | 10/20 |
| iso | top5 | struct | -0.0033 | [-0.0136, +0.0063] | [-0.0111, +0.0042] | 1/4 |
| iso | top5 | namefam20 | -0.0009 | [-0.0045, +0.0027] | [-0.0058, +0.0040] | 9/20 |
| iso | rank_pct | struct | +0.0005 | [-0.0022, +0.0029] | [-0.0019, +0.0027] | 2/4 |
| iso | rank_pct | namefam20 | -0.0001 | [-0.0017, +0.0015] | [-0.0031, +0.0029] | 11/20 |

No descriptive row shows a reliable difference.

### Information only: ridge letters_name+candidate vs letters_name+reference (not part of the verdict)

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | +0.0025 | [-0.0073, +0.0138] | [-0.0044, +0.0088] | 1/4 |
| pom | top1 | namefam20 | -0.0005 | [-0.0040, +0.0030] | [-0.0042, +0.0033] | 9/20 |
| pom | top5 | struct | +0.0008 | [-0.0058, +0.0071] | [-0.0057, +0.0070] | 2/4 |
| pom | top5 | namefam20 | -0.0031 | [-0.0071, +0.0009] | [-0.0076, +0.0014] | 7/20 |

### Information only: each side at its own chosen layers (not part of the pre-registered verdict)

Candidate `q3b_4bit_mean` chose pom 16, iso 10; reference `q3b_bf16_mean` chose pom 10, iso 14. Same delta rows (wproc k=256, candidate minus reference) but each side at the layers it selects for itself on struct_s0, as the ladder rows are evaluated. The EQUIVALENT / NOT EQUIVALENT verdict above is unchanged by this table.

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | -0.0113 | [-0.0288, +0.0065] | [-0.0251, +0.0026] | 1/4 |
| pom | top1 | namefam20 | -0.0030 | [-0.0105, +0.0040] | [-0.0135, +0.0076] | 8/20 |
| pom | top5 | struct | +0.0008 | [-0.0126, +0.0146] | [-0.0128, +0.0138] | 2/4 |
| pom | top5 | namefam20 | -0.0066 | [-0.0157, +0.0022] | [-0.0198, +0.0078] | 7/20 |
| iso | nn_jaccard | struct | +0.0059 | [-0.0047, +0.0165] | [-0.0004, +0.0125] | 2/4 |
| iso | nn_jaccard | namefam20 | -0.0065 | [-0.0105, -0.0022] | [-0.0123, -0.0010] | 2/20 |

## Layer choice and activation dtype

Note on layer choice and precision: 4-bit quantization can shift the layer a model chooses on struct_s0 (q1p5b_4bit_mean chose pom 5 and iso 5 against base_A_mean pom 5 and iso 8; q3b_4bit_mean chose pom 16 and iso 10 against q3b_bf16_mean pom 10 and iso 14), so the 7B and 14B ladder rows use layers chosen by the 4-bit model itself, which the fixed-layer bridges above do not test; the 4-bit MLX activations are float16 (meta activation_dtype), not the float32 or bfloat16 of the HF runs.

