# v1 vs v2 (stage 1e)

v1 = original run (`results/`, `src_v1/`). v2 = rerun with the review fixes (`results/v2/`): fp32 random-init model, stereo-only name cleaning (names also determine the name type), exact PCA (`svd_solver="full"`), train-median chem_fp imputation, `sub_fs` composition fix. Everything else is the same config. Namefam splits are rebuilt from the v2 prompt names with the same tau rule.

**Primary numbers: mean over struct_s1..s4 (namefam_s1..s4)** for both versions (struct_s0 / namefam_s0 selected the layers; v1 numbers are recomputed on s1..s4 from the stored v1 results, so they differ slightly from the 5-split v1 summaries). Columns are `v1 | v2 | v2 - v1`. `**` marks a change with |delta| > 0.01 (top1, top5, nn_jaccard, auroc, dim_r and deltas of those) or > 0.003 (rank_pct). 5-split means are in section 7.

## 1. s1b headline (wproc k=256, each run at its own struct_s0-best layer)

### 1. pom

| row | top1 v1 | top1 v2 | d | top5 v1 | top5 v2 | d | rank_pct v1 | rank_pct v2 | d | nn_jaccard v1 | nn_jaccard v2 | d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shuffled control (base_A) | 0.002 | 0.002 | +0.000 | 0.008 | 0.007 | -0.001 | 0.503 | 0.504 | +0.001 | 0.058 | 0.059 | +0.001 |
| rand_A | 0.207 | 0.207 | +0.000 | 0.491 | 0.491 | -0.000 | 0.051 | 0.051 | -0.000 | 0.341 | 0.340 | -0.000 |
| rand_A_mean | 0.230 | 0.229 | -0.000 | 0.534 | 0.531 | -0.003 | 0.035 | 0.035 | -0.000 | 0.372 | 0.372 | -0.001 |
| letters_name | 0.285 | 0.284 | -0.001 | 0.634 | 0.637 | +0.002 | 0.021 | 0.021 | -0.000 | 0.430 | 0.430 | -0.000 |
| letters_iupac | 0.413 | 0.413 | +0.000 | 0.770 | 0.770 | +0.000 | 0.006 | 0.006 | +0.000 | 0.547 | 0.547 | +0.000 |
| base_ID | 0.007 | 0.007 | +0.000 | 0.027 | 0.027 | +0.000 | 0.363 | 0.363 | +0.000 | 0.080 | 0.080 | +0.000 |
| minilm_name | 0.250 | 0.251 | +0.002 | 0.535 | 0.533 | -0.001 | 0.041 | 0.041 | -0.000 | 0.382 | 0.384 | +0.002 |
| minilm_A | 0.242 | 0.242 | -0.000 | 0.538 | 0.537 | -0.000 | 0.038 | 0.038 | -0.000 | 0.376 | 0.377 | +0.001 |
| chem_fp | 0.638 | 0.638 | -0.000 | 0.920 | 0.920 | +0.000 | 0.002 | 0.002 | +0.000 | 0.736 | 0.736 | -0.000 |
| base_A | 0.235 | 0.233 | -0.002 | 0.531 | 0.531 | +0.001 | 0.036 | 0.035 | -0.001 | 0.383 | 0.381 | -0.002 |
| base_A_mean | 0.285 | 0.285 | +0.000 | 0.602 | 0.602 | +0.000 | 0.024 | 0.024 | -0.000 | 0.429 | 0.428 | -0.001 |
| inst_A | 0.233 | 0.235 | +0.002 | 0.533 | 0.531 | -0.001 | 0.036 | 0.036 | -0.001 | 0.381 | 0.382 | +0.002 |
| inst_A_mean | 0.294 | 0.295 | +0.000 | 0.606 | 0.610 | +0.004 | 0.025 | 0.025 | -0.000 | 0.435 | 0.435 | +0.000 |
| base_B | 0.183 | 0.185 | +0.001 | 0.458 | 0.458 | +0.000 | 0.045 | 0.045 | -0.000 | 0.335 | 0.334 | -0.000 |
| base_IUPAC | 0.352 | 0.352 | +0.000 | 0.718 | 0.718 | +0.000 | 0.009 | 0.009 | +0.000 | 0.496 | 0.496 | +0.000 |
| inst_IUPAC | 0.345 | 0.345 | +0.000 | 0.719 | 0.719 | +0.000 | 0.008 | 0.008 | +0.000 | 0.488 | 0.488 | -0.000 |

### 1. iso

| row | top1 v1 | top1 v2 | d | top5 v1 | top5 v2 | d | rank_pct v1 | rank_pct v2 | d | nn_jaccard v1 | nn_jaccard v2 | d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shuffled control (base_A) | 0.001 | 0.001 | +0.001 | 0.005 | 0.005 | -0.000 | 0.510 | 0.510 | -0.000 | 0.055 | 0.056 | +0.001 |
| rand_A | 0.029 | 0.028 | -0.001 | 0.099 | 0.099 | -0.000 | 0.189 | 0.189 | -0.000 | 0.190 | 0.189 | -0.002 |
| rand_A_mean | 0.029 | 0.030 | +0.001 | 0.110 | 0.111 | +0.001 | 0.171 | 0.171 | -0.000 | 0.201 | 0.202 | +0.001 |
| letters_name | 0.036 | 0.036 | +0.000 | 0.136 | 0.137 | +0.002 | 0.136 | 0.136 | -0.000 | 0.230 | 0.230 | +0.001 |
| letters_iupac | 0.043 | 0.043 | +0.000 | 0.157 | 0.157 | +0.000 | 0.114 | 0.114 | -0.000 | 0.258 | 0.258 | +0.000 |
| base_ID | 0.002 | 0.002 | +0.000 | 0.013 | 0.013 | +0.000 | 0.412 | 0.412 | -0.000 | 0.077 | 0.077 | +0.000 |
| minilm_name | 0.024 | 0.024 | +0.001 | 0.101 | 0.101 | -0.001 | 0.174 | 0.174 | -0.000 | 0.197 | 0.197 | +0.001 |
| minilm_A | 0.025 | 0.024 | -0.001 | 0.100 | 0.100 | +0.000 | 0.170 | 0.169 | -0.000 | 0.197 | 0.197 | -0.000 |
| chem_fp | 0.043 | 0.043 | +0.000 | 0.167 | 0.167 | -0.000 | 0.104 | 0.104 | -0.000 | 0.265 | 0.265 | +0.000 |
| base_A | 0.023 | 0.022 | -0.002 | 0.111 | 0.110 | -0.000 | 0.163 | 0.163 | +0.000 | 0.208 | 0.207 | -0.001 |
| base_A_mean | 0.034 | 0.033 | -0.001 | 0.124 | 0.123 | -0.001 | 0.143 | 0.142 | -0.000 | 0.222 | 0.221 | -0.001 |
| inst_A | 0.027 | 0.028 | +0.001 | 0.108 | 0.107 | -0.001 | 0.166 | 0.166 | -0.000 | 0.209 | 0.209 | -0.001 |
| inst_A_mean | 0.030 | 0.035 | +0.005 | 0.120 | 0.124 | +0.004 | 0.151 | 0.143 | -0.008** | 0.214 | 0.224 | +0.010 |
| base_B | 0.023 | 0.024 | +0.001 | 0.098 | 0.098 | +0.000 | 0.179 | 0.179 | +0.000 | 0.204 | 0.205 | +0.001 |
| base_IUPAC | 0.033 | 0.033 | +0.000 | 0.135 | 0.135 | +0.000 | 0.137 | 0.137 | +0.000 | 0.230 | 0.230 | +0.000 |
| inst_IUPAC | 0.031 | 0.031 | +0.000 | 0.135 | 0.135 | +0.000 | 0.137 | 0.137 | -0.000 | 0.228 | 0.228 | +0.000 |

## 2. Best layers (chosen on struct_s0 only)

| run | pom wproc v1 | pom wproc v2 | iso wproc v1 | iso wproc v2 | pom plain v1 | pom plain v2 | iso plain v1 | iso plain v2 |
|---|---|---|---|---|---|---|---|---|
| base_A | 8 | 8 | 11 | 11 | 12 | 9 ** | 8 | 12 ** |
| base_A_mean | 5 | 5 | 8 | 8 | 6 | 6 | 6 | 6 |
| inst_A | 8 | 8 | 9 | 9 | 9 | 11 ** | 8 | 8 |
| inst_A_mean | 6 | 6 | 13 | 8 ** | 6 | 6 | 6 | 6 |
| rand_A | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| rand_A_mean | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| base_B | 22 | 22 | 16 | 16 | 6 | 9 ** | 23 | 22 ** |
| base_ID | 2 | 2 | 22 | 22 | 14 | 14 | 14 | 14 |
| base_IUPAC | 8 | 8 | 12 | 12 | 2 | 2 | 8 | 8 |
| inst_IUPAC | 8 | 8 | 11 | 11 | 2 | 2 | 9 | 9 |

(`**` = the best layer moved.)

## 3. Added-value deltas (ridge_concat, combination minus base alone, mean over struct_s1..s4)

| combination | d top1 v1 | v2 | d | splits>0 v1 / v2 | d nn_jaccard v1 | v2 | d | splits>0 v1 / v2 | d auroc138 v1 | v2 | d | splits>0 v1 / v2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| letters_name+base_A | 0.040 | 0.031 | -0.009 | 4/4 / 4/4 | 0.035 | 0.029 | -0.005 | 4/4 / 4/4 | -0.005 | -0.004 | +0.001 | 0/4 / 0/4 |
| letters_name+base_A_mean | 0.055 | 0.051 | -0.004 | 4/4 / 4/4 | 0.046 | 0.045 | -0.001 | 4/4 / 4/4 | 0.000 | 0.001 | +0.000 | 2/4 / 2/4 |
| letters_name+inst_A | 0.032 | 0.030 | -0.002 | 4/4 / 4/4 | 0.027 | 0.031 | +0.004 | 4/4 / 4/4 | -0.005 | -0.004 | +0.001 | 0/4 / 1/4 |
| letters_name+rand_A | 0.023 | 0.021 | -0.002 | 4/4 / 4/4 | 0.017 | 0.018 | +0.001 | 4/4 / 4/4 | -0.009 | -0.009 | +0.000 | 0/4 / 0/4 |
| letters_name+rand_A_mean | 0.020 | 0.016 | -0.004 | 4/4 / 4/4 | 0.015 | 0.013 | -0.001 | 4/4 / 4/4 | -0.004 | -0.005 | -0.001 | 0/4 / 0/4 |
| letters_name+minilm_name | 0.045 | 0.037 | -0.008 | 4/4 / 4/4 | 0.037 | 0.033 | -0.004 | 4/4 / 4/4 | -0.009 | -0.008 | +0.001 | 0/4 / 0/4 |
| chem_fp+base_A | 0.002 | 0.008 | +0.006 | 2/4 / 3/4 | 0.005 | 0.007 | +0.002 | 3/4 / 4/4 | -0.006 | -0.006 | +0.000 | 0/4 / 0/4 |
| chem_fp+base_A_mean | 0.009 | 0.014 | +0.005 | 3/4 / 4/4 | 0.010 | 0.013 | +0.003 | 3/4 / 4/4 | -0.005 | -0.005 | -0.000 | 0/4 / 0/4 |
| chem_fp+letters_name | 0.015 | 0.017 | +0.002 | 3/4 / 4/4 | 0.015 | 0.016 | +0.001 | 3/4 / 3/4 | -0.005 | -0.005 | -0.000 | 0/4 / 0/4 |
| chem_fp+minilm_name | 0.013 | 0.009 | -0.004 | 4/4 / 4/4 | 0.010 | 0.007 | -0.003 | 4/4 / 4/4 | -0.011 | -0.011 | +0.000 | 0/4 / 0/4 |

### 3b. Trained minus random (combination with the trained run minus the same combination with the random-init control)

| contrast | metric | v1 | v2 | d | splits>0 v1 / v2 |
|---|---|---|---|---|---|
| letters_name+base_A minus letters_name+rand_A | pom top1 | 0.017 | 0.009 | -0.008 | 4/4 / 3/4 |
| letters_name+base_A minus letters_name+rand_A | pom nn_jaccard | 0.018 | 0.012 | -0.007 | 4/4 / 4/4 |
| letters_name+base_A minus letters_name+rand_A | auroc138 | 0.004 | 0.004 | +0.001 | 3/4 / 3/4 |
| letters_name+base_A_mean minus letters_name+rand_A_mean | pom top1 | 0.035 | 0.034 | -0.001 | 4/4 / 4/4 |
| letters_name+base_A_mean minus letters_name+rand_A_mean | pom nn_jaccard | 0.031 | 0.032 | +0.000 | 4/4 / 4/4 |
| letters_name+base_A_mean minus letters_name+rand_A_mean | auroc138 | 0.004 | 0.006 | +0.002 | 4/4 / 4/4 |

## 4. Common vs systematic names, struct splits (s1c per-query; wproc k=256; ranking among all test molecules)

Point deltas (A minus letters_name), mean over struct_s1..s4. Name type is now computed from the prompt name, so the common/systematic subsets themselves changed (13 molecules move from systematic to common).

| target | pair | subset | top1 v1 | top1 v2 | d | top5 v1 | top5 v2 | d | nn_jaccard v1 | nn_jaccard v2 | d | rank_pct v1 | rank_pct v2 | d | splits>0 top1 v1 / v2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pom | base_A_mean - letters_name | all | 0.000 | 0.001 | +0.001 | -0.032 | -0.034 | -0.002 | -0.001 | -0.002 | -0.001 | 0.004 | 0.003 | -0.000 | 2/4 / 2/4 |
| pom | base_A_mean - letters_name | common | 0.059 | 0.065 | +0.006 | 0.051 | 0.050 | -0.001 | 0.053 | 0.059 | +0.006 | 0.005 | 0.005 | +0.000 | 4/4 / 4/4 |
| pom | base_A_mean - letters_name | systematic | -0.020 | -0.021 | -0.001 | -0.061 | -0.064 | -0.003 | -0.020 | -0.023 | -0.003 | 0.003 | 0.003 | -0.000 | 1/4 / 1/4 |
| pom | inst_A_mean - letters_name | all | 0.009 | 0.010 | +0.001 | -0.028 | -0.026 | +0.002 | 0.005 | 0.006 | +0.001 | 0.004 | 0.004 | +0.000 | 3/4 / 3/4 |
| pom | inst_A_mean - letters_name | common | 0.071 | 0.075 | +0.004 | 0.046 | 0.050 | +0.004 | 0.058 | 0.060 | +0.003 | 0.005 | 0.005 | -0.000 | 4/4 / 4/4 |
| pom | inst_A_mean - letters_name | systematic | -0.011 | -0.011 | -0.000 | -0.053 | -0.053 | +0.001 | -0.013 | -0.013 | -0.000 | 0.003 | 0.004 | +0.000 | 1/4 / 1/4 |
| iso | base_A_mean - letters_name | all | -0.001 | -0.003 | -0.002 | -0.012 | -0.015 | -0.003 | -0.008 | -0.009 | -0.001 | 0.007 | 0.007 | -0.000 | 1/4 / 1/4 |
| iso | base_A_mean - letters_name | common | 0.005 | 0.006 | +0.001 | -0.007 | -0.012 | -0.005 | -0.002 | 0.003 | +0.005 | 0.004 | 0.004 | -0.000 | 3/4 / 3/4 |
| iso | base_A_mean - letters_name | systematic | -0.004 | -0.006 | -0.002 | -0.014 | -0.016 | -0.002 | -0.010 | -0.014 | -0.003 | 0.008 | 0.008 | -0.000 | 1/4 / 1/4 |
| iso | inst_A_mean - letters_name | all | -0.005 | -0.001 | +0.004 | -0.016 | -0.014 | +0.002 | -0.016 | -0.007 | +0.009 | 0.015 | 0.007 | -0.007** | 0/4 / 1/4 |
| iso | inst_A_mean - letters_name | common | 0.001 | 0.008 | +0.007 | -0.013 | -0.009 | +0.004 | -0.012 | 0.004 | +0.016** | 0.011 | 0.006 | -0.005** | 2/4 / 3/4 |
| iso | inst_A_mean - letters_name | systematic | -0.007 | -0.004 | +0.003 | -0.017 | -0.016 | +0.002 | -0.017 | -0.011 | +0.007 | 0.016 | 0.008 | -0.008** | 0/4 / 1/4 |

## 5. s1d name-family splits (wproc k=256; mean over namefam_s1..s4)

### 5a. Headline

**pom**

| row | top1 v1 | top1 v2 | d | top5 v1 | top5 v2 | d | nn_jaccard v1 | nn_jaccard v2 | d | rank_pct v1 | rank_pct v2 | d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rand_A | 0.103 | 0.108 | +0.005 | 0.274 | 0.277 | +0.002 | 0.219 | 0.233 | +0.014** | 0.092 | 0.090 | -0.002 |
| rand_A_mean | 0.120 | 0.122 | +0.001 | 0.307 | 0.311 | +0.003 | 0.243 | 0.249 | +0.006 | 0.074 | 0.076 | +0.002 |
| base_A | 0.136 | 0.138 | +0.002 | 0.354 | 0.363 | +0.009 | 0.283 | 0.291 | +0.009 | 0.065 | 0.061 | -0.004** |
| base_A_mean | 0.168 | 0.171 | +0.003 | 0.399 | 0.406 | +0.007 | 0.312 | 0.327 | +0.015** | 0.049 | 0.050 | +0.001 |
| inst_A | 0.131 | 0.136 | +0.005 | 0.351 | 0.362 | +0.010** | 0.276 | 0.287 | +0.011** | 0.066 | 0.064 | -0.002 |
| inst_A_mean | 0.170 | 0.174 | +0.004 | 0.408 | 0.414 | +0.006 | 0.315 | 0.327 | +0.011** | 0.046 | 0.047 | +0.001 |
| letters_name | 0.169 | 0.178 | +0.009 | 0.401 | 0.409 | +0.008 | 0.309 | 0.328 | +0.018** | 0.040 | 0.039 | -0.001 |
| letters_iupac | 0.312 | 0.316 | +0.003 | 0.614 | 0.611 | -0.003 | 0.450 | 0.465 | +0.015** | 0.013 | 0.013 | -0.000 |
| minilm_name | 0.134 | 0.131 | -0.003 | 0.324 | 0.314 | -0.010** | 0.264 | 0.266 | +0.002 | 0.082 | 0.080 | -0.003 |
| base_IUPAC | 0.280 | 0.274 | -0.007 | 0.600 | 0.596 | -0.004 | 0.422 | 0.424 | +0.002 | 0.019 | 0.017 | -0.002 |
| chem_fp | 0.581 | 0.579 | -0.002 | 0.871 | 0.868 | -0.002 | 0.683 | 0.688 | +0.005 | 0.003 | 0.003 | +0.000 |
| base_ID | 0.007 | 0.006 | -0.002 | 0.025 | 0.021 | -0.004 | 0.076 | 0.075 | -0.001 | 0.379 | 0.378 | -0.001 |

**iso**

| row | top1 v1 | top1 v2 | d | top5 v1 | top5 v2 | d | nn_jaccard v1 | nn_jaccard v2 | d | rank_pct v1 | rank_pct v2 | d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rand_A | 0.012 | 0.013 | +0.001 | 0.050 | 0.053 | +0.003 | 0.128 | 0.129 | +0.001 | 0.256 | 0.259 | +0.003 |
| rand_A_mean | 0.012 | 0.016 | +0.004 | 0.056 | 0.059 | +0.003 | 0.141 | 0.141 | +0.000 | 0.245 | 0.243 | -0.002 |
| base_A | 0.013 | 0.017 | +0.004 | 0.060 | 0.064 | +0.004 | 0.164 | 0.168 | +0.005 | 0.216 | 0.210 | -0.006** |
| base_A_mean | 0.018 | 0.019 | +0.001 | 0.068 | 0.068 | +0.001 | 0.172 | 0.172 | +0.000 | 0.197 | 0.199 | +0.002 |
| inst_A | 0.012 | 0.017 | +0.005 | 0.066 | 0.064 | -0.002 | 0.159 | 0.164 | +0.005 | 0.224 | 0.220 | -0.004** |
| inst_A_mean | 0.018 | 0.020 | +0.003 | 0.066 | 0.069 | +0.003 | 0.167 | 0.170 | +0.003 | 0.204 | 0.199 | -0.005** |
| letters_name | 0.019 | 0.020 | +0.002 | 0.069 | 0.075 | +0.005 | 0.179 | 0.192 | +0.013** | 0.194 | 0.194 | -0.000 |
| letters_iupac | 0.024 | 0.025 | +0.001 | 0.099 | 0.100 | +0.001 | 0.209 | 0.219 | +0.010 | 0.160 | 0.156 | -0.004** |
| minilm_name | 0.013 | 0.014 | +0.001 | 0.049 | 0.053 | +0.005 | 0.141 | 0.148 | +0.007 | 0.244 | 0.241 | -0.003** |
| base_IUPAC | 0.022 | 0.024 | +0.002 | 0.090 | 0.096 | +0.006 | 0.184 | 0.191 | +0.007 | 0.179 | 0.174 | -0.004** |
| chem_fp | 0.030 | 0.031 | +0.001 | 0.121 | 0.129 | +0.008 | 0.226 | 0.221 | -0.005 | 0.142 | 0.137 | -0.005** |
| base_ID | 0.003 | 0.002 | -0.001 | 0.010 | 0.009 | -0.001 | 0.066 | 0.061 | -0.005 | 0.428 | 0.427 | -0.001 |

### 5b. Deltas against letters_name and added value (point deltas, mean over namefam_s1..s4)

| target | pair | subset | top1 v1 | top1 v2 | d | top5 v1 | top5 v2 | d | nn_jaccard v1 | nn_jaccard v2 | d | rank_pct v1 | rank_pct v2 | d | splits>0 top1 v1 / v2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pom | base_A_mean - letters_name | all | -0.001 | -0.007 | -0.006 | -0.003 | -0.004 | -0.001 | 0.002 | -0.000 | -0.003 | 0.009 | 0.012 | +0.002 | 2/4 / 1/4 |
| pom | base_A_mean - letters_name | common | -0.003 | 0.006 | +0.009 | -0.003 | 0.030 | +0.033** | 0.019 | 0.016 | -0.003 | 0.005 | 0.018 | +0.012** | 2/4 / 3/4 |
| pom | base_A_mean - letters_name | systematic | 0.001 | -0.012 | -0.012** | -0.002 | -0.017 | -0.015** | -0.004 | -0.007 | -0.003 | 0.011 | 0.009 | -0.001 | 2/4 / 1/4 |
| pom | inst_A_mean - letters_name | all | 0.001 | -0.004 | -0.005 | 0.007 | 0.005 | -0.002 | 0.006 | -0.001 | -0.007 | 0.007 | 0.009 | +0.002 | 2/4 / 2/4 |
| pom | inst_A_mean - letters_name | common | -0.011 | 0.015 | +0.025** | 0.016 | 0.045 | +0.028** | 0.019 | 0.025 | +0.006 | 0.000 | 0.010 | +0.009** | 1/4 / 3/4 |
| pom | inst_A_mean - letters_name | systematic | 0.006 | -0.011 | -0.016** | 0.004 | -0.010 | -0.014** | 0.001 | -0.011 | -0.012** | 0.009 | 0.009 | -0.000 | 3/4 / 1/4 |
| iso | base_A_mean - letters_name | all | -0.001 | -0.001 | -0.001 | -0.002 | -0.006 | -0.005 | -0.007 | -0.020 | -0.012** | 0.003 | 0.005 | +0.002 | 2/4 / 2/4 |
| iso | base_A_mean - letters_name | common | 0.005 | 0.001 | -0.003 | -0.001 | 0.001 | +0.002 | -0.004 | -0.042 | -0.037** | -0.006 | 0.001 | +0.007** | 2/4 / 2/4 |
| iso | base_A_mean - letters_name | systematic | -0.003 | -0.002 | +0.000 | -0.002 | -0.009 | -0.007 | -0.008 | -0.011 | -0.003 | 0.006 | 0.006 | +0.000 | 1/4 / 1/4 |
| iso | inst_A_mean - letters_name | all | -0.001 | 0.000 | +0.001 | -0.003 | -0.006 | -0.003 | -0.012 | -0.021 | -0.009 | 0.010 | 0.005 | -0.004** | 2/4 / 2/4 |
| iso | inst_A_mean - letters_name | common | -0.001 | 0.006 | +0.007 | -0.008 | 0.007 | +0.015** | -0.018 | -0.039 | -0.021** | 0.001 | -0.000 | -0.001 | 1/4 / 2/4 |
| iso | inst_A_mean - letters_name | systematic | -0.001 | -0.002 | -0.001 | -0.001 | -0.010 | -0.009 | -0.010 | -0.014 | -0.004 | 0.013 | 0.007 | -0.006** | 2/4 / 1/4 |

Added value (ridge_concat; combination minus base alone, and trained minus random):

| target | contrast | top1 v1 | top1 v2 | d | top5 v1 | top5 v2 | d | nn_jaccard v1 | nn_jaccard v2 | d | rank_pct v1 | rank_pct v2 | d | splits>0 top1 v1 / v2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pom | letters_name+base_A_mean - letters_name@named | 0.025 | 0.043 | +0.018** | 0.056 | 0.062 | +0.006 | 0.030 | 0.043 | +0.013** | -0.011 | -0.012 | -0.001 | 4/4 / 4/4 |
| pom | letters_name+rand_A_mean - letters_name@named | 0.006 | 0.016 | +0.011** | 0.013 | 0.018 | +0.005 | 0.003 | 0.011 | +0.008 | -0.001 | 0.001 | +0.001 | 3/4 / 4/4 |
| pom | chem_fp+base_A_mean - chem_fp@named | -0.010 | -0.014 | -0.003 | 0.002 | -0.006 | -0.008 | -0.008 | -0.010 | -0.002 | 0.000 | 0.000 | +0.000 | 0/4 / 0/4 |
| pom | letters_name+base_A_mean - letters_name+rand_A_mean | 0.019 | 0.027 | +0.008 | 0.043 | 0.044 | +0.001 | 0.027 | 0.032 | +0.005 | -0.010 | -0.013 | -0.003 | 4/4 / 4/4 |
| iso | letters_name+base_A_mean - letters_name@named | 0.003 | 0.003 | +0.000 | 0.010 | 0.013 | +0.003 | 0.008 | 0.012 | +0.004 | -0.011 | -0.009 | +0.002 | 3/4 / 2/4 |
| iso | letters_name+rand_A_mean - letters_name@named | 0.001 | 0.001 | -0.000 | -0.000 | 0.004 | +0.004 | -0.000 | 0.000 | +0.001 | 0.003 | 0.003 | +0.000 | 2/4 / 2/4 |
| iso | chem_fp+base_A_mean - chem_fp@named | 0.004 | -0.001 | -0.005 | 0.009 | 0.005 | -0.004 | 0.003 | 0.005 | +0.002 | 0.001 | 0.003 | +0.002 | 3/4 / 3/4 |
| iso | letters_name+base_A_mean - letters_name+rand_A_mean | 0.001 | 0.002 | +0.001 | 0.011 | 0.010 | -0.001 | 0.009 | 0.012 | +0.003 | -0.014 | -0.012 | +0.002 | 2/4 / 2/4 |

## 6. Do the four conclusions change?

Rule (fixed here, applied identically to v1 and v2): a contrast is `positive` if its mean over the four primary splits is > 0 and at least 3 of 4 split deltas are > 0, `negative` if the mean is < 0 and at least 3 of 4 are < 0, otherwise `mixed`. A conclusion is `CHANGED` if the category differs between v1 and v2. Contrasts are point deltas on the primary metric (pom top1, iso nn_jaccard).

| conclusion / contrast | v1 category | v1 mean | v2 category | v2 mean | verdict |
|---|---|---|---|---|---|
| 1. letters vs base_A_mean overall, struct, pom top1 (base_A_mean minus letters_name) | mixed | +0.0003 | mixed | +0.0010 | unchanged |
| 1. letters vs base_A_mean overall, struct, iso nn_jaccard (base_A_mean minus letters_name) | negative | -0.0077 | negative | -0.0090 | unchanged |
| 2. common-name edge, struct, pom top1 (base_A_mean minus letters_name, common) | positive | +0.0593 | positive | +0.0649 | unchanged |
| 2. common-name edge, namefam, pom top1 (base_A_mean minus letters_name, common) | mixed | -0.0034 | positive | +0.0058 | CHANGED |
| 2. common-name edge, struct, pom top5 (base_A_mean minus letters_name, common) | positive | +0.0509 | positive | +0.0501 | unchanged |
| 2. common-name edge, namefam, pom top5 (base_A_mean minus letters_name, common) | negative | -0.0034 | positive | +0.0301 | CHANGED |
| 2. common-name edge, struct, iso nn_jaccard (base_A_mean minus letters_name, common) | negative | -0.0016 | positive | +0.0034 | CHANGED |
| 2. common-name edge, namefam, iso nn_jaccard (base_A_mean minus letters_name, common) | mixed | -0.0044 | negative | -0.0418 | CHANGED |
| 3. added value over letters, trained: letters_name+base_A_mean minus letters_name, pom top1 | positive | +0.0551 | positive | +0.0508 | unchanged |
| 3. added value over letters, random control: letters_name+rand_A_mean minus letters_name, pom top1 | positive | +0.0199 | positive | +0.0164 | unchanged |
| 3. trained minus random (letters_name+base_A_mean minus letters_name+rand_A_mean), pom top1 | positive | +0.0352 | positive | +0.0345 | unchanged |
| 3. added value over letters, trained: letters_name+base_A_mean minus letters_name, auroc138 | mixed | +0.0004 | mixed | +0.0007 | unchanged |
| 3. added value over letters, random control: letters_name+rand_A_mean minus letters_name, auroc138 | negative | -0.0037 | negative | -0.0049 | unchanged |
| 3. trained minus random (letters_name+base_A_mean minus letters_name+rand_A_mean), auroc138 | positive | +0.0040 | positive | +0.0056 | unchanged |
| 4. over chem_fp: chem_fp+base_A_mean minus chem_fp, pom top1 | positive | +0.0088 | positive | +0.0138 | unchanged |
| 4. over chem_fp: chem_fp+base_A_mean minus chem_fp, pom nn_jaccard | positive | +0.0101 | positive | +0.0126 | unchanged |
| 4. over chem_fp: chem_fp+base_A_mean minus chem_fp, auroc138 | negative | -0.0052 | negative | -0.0055 | unchanged |
| 3. namefam: letters_name+base_A_mean minus letters_name, pom top1 | positive | +0.0246 | positive | +0.0428 | unchanged |
| 4. namefam: chem_fp+base_A_mean minus chem_fp, pom top1 | negative | -0.0103 | negative | -0.0136 | unchanged |
| 3. namefam: letters_name+base_A_mean minus letters_name, pom nn_jaccard | positive | +0.0298 | positive | +0.0426 | unchanged |
| 4. namefam: chem_fp+base_A_mean minus chem_fp, pom nn_jaccard | negative | -0.0084 | negative | -0.0103 | unchanged |

4 of 21 contrasts change category. Changed: 2. common-name edge, namefam, pom top1 (base_A_mean minus letters_name, common); 2. common-name edge, namefam, pom top5 (base_A_mean minus letters_name, common); 2. common-name edge, struct, iso nn_jaccard (base_A_mean minus letters_name, common); 2. common-name edge, namefam, iso nn_jaccard (base_A_mean minus letters_name, common).

## 7. Same headline over all five splits (struct_s0..s4)

### 7. pom

| row | top1 v1 | top1 v2 | d | top5 v1 | top5 v2 | d | rank_pct v1 | rank_pct v2 | d | nn_jaccard v1 | nn_jaccard v2 | d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shuffled control (base_A) | 0.002 | 0.001 | -0.000 | 0.008 | 0.007 | -0.001 | 0.495 | 0.496 | +0.001 | 0.058 | 0.058 | +0.000 |
| rand_A | 0.209 | 0.208 | -0.000 | 0.483 | 0.482 | -0.001 | 0.051 | 0.050 | -0.000 | 0.340 | 0.339 | -0.001 |
| rand_A_mean | 0.228 | 0.229 | +0.002 | 0.529 | 0.525 | -0.004 | 0.035 | 0.035 | -0.000 | 0.368 | 0.370 | +0.001 |
| letters_name | 0.288 | 0.288 | +0.000 | 0.634 | 0.635 | +0.001 | 0.021 | 0.021 | -0.000 | 0.431 | 0.431 | +0.000 |
| letters_iupac | 0.418 | 0.418 | +0.000 | 0.773 | 0.773 | +0.000 | 0.006 | 0.006 | +0.000 | 0.549 | 0.549 | +0.000 |
| base_ID | 0.009 | 0.009 | +0.000 | 0.029 | 0.029 | +0.000 | 0.363 | 0.363 | +0.000 | 0.081 | 0.081 | +0.000 |
| minilm_name | 0.247 | 0.248 | +0.001 | 0.532 | 0.531 | -0.000 | 0.041 | 0.041 | -0.000 | 0.380 | 0.382 | +0.002 |
| minilm_A | 0.244 | 0.244 | +0.001 | 0.536 | 0.534 | -0.001 | 0.039 | 0.038 | -0.000 | 0.378 | 0.379 | +0.001 |
| chem_fp | 0.648 | 0.648 | +0.000 | 0.925 | 0.925 | +0.000 | 0.002 | 0.002 | +0.000 | 0.744 | 0.744 | +0.000 |
| base_A | 0.237 | 0.237 | +0.000 | 0.527 | 0.528 | +0.001 | 0.036 | 0.035 | -0.001 | 0.383 | 0.384 | +0.000 |
| base_A_mean | 0.288 | 0.290 | +0.002 | 0.603 | 0.604 | +0.000 | 0.024 | 0.024 | -0.000 | 0.430 | 0.430 | +0.000 |
| inst_A | 0.234 | 0.234 | -0.000 | 0.527 | 0.527 | +0.000 | 0.037 | 0.036 | -0.001 | 0.379 | 0.380 | +0.001 |
| inst_A_mean | 0.295 | 0.295 | +0.001 | 0.608 | 0.612 | +0.004 | 0.024 | 0.024 | -0.000 | 0.435 | 0.435 | +0.001 |
| base_B | 0.185 | 0.186 | +0.001 | 0.455 | 0.455 | +0.000 | 0.045 | 0.045 | -0.000 | 0.335 | 0.335 | -0.000 |
| base_IUPAC | 0.357 | 0.357 | +0.000 | 0.719 | 0.719 | +0.000 | 0.009 | 0.009 | +0.000 | 0.499 | 0.499 | +0.000 |
| inst_IUPAC | 0.351 | 0.351 | +0.000 | 0.719 | 0.719 | +0.000 | 0.009 | 0.009 | +0.000 | 0.492 | 0.492 | -0.000 |

### 7. iso

| row | top1 v1 | top1 v2 | d | top5 v1 | top5 v2 | d | rank_pct v1 | rank_pct v2 | d | nn_jaccard v1 | nn_jaccard v2 | d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shuffled control (base_A) | 0.001 | 0.001 | +0.000 | 0.005 | 0.004 | -0.001 | 0.505 | 0.505 | -0.000 | 0.057 | 0.057 | +0.000 |
| rand_A | 0.028 | 0.028 | -0.000 | 0.101 | 0.099 | -0.001 | 0.193 | 0.193 | -0.000 | 0.187 | 0.186 | -0.001 |
| rand_A_mean | 0.029 | 0.031 | +0.001 | 0.111 | 0.111 | -0.001 | 0.174 | 0.173 | -0.000 | 0.198 | 0.199 | +0.001 |
| letters_name | 0.037 | 0.037 | +0.000 | 0.135 | 0.136 | +0.000 | 0.137 | 0.137 | -0.000 | 0.229 | 0.230 | +0.001 |
| letters_iupac | 0.042 | 0.042 | +0.000 | 0.155 | 0.155 | +0.000 | 0.115 | 0.115 | -0.000 | 0.255 | 0.255 | +0.000 |
| base_ID | 0.002 | 0.002 | +0.000 | 0.013 | 0.013 | +0.000 | 0.413 | 0.413 | -0.000 | 0.077 | 0.077 | +0.000 |
| minilm_name | 0.025 | 0.026 | +0.001 | 0.102 | 0.102 | -0.000 | 0.176 | 0.176 | -0.000 | 0.197 | 0.198 | +0.000 |
| minilm_A | 0.026 | 0.025 | -0.000 | 0.101 | 0.101 | +0.000 | 0.172 | 0.172 | -0.000 | 0.197 | 0.197 | +0.000 |
| chem_fp | 0.042 | 0.042 | +0.000 | 0.167 | 0.166 | -0.000 | 0.104 | 0.104 | -0.000 | 0.261 | 0.261 | +0.000 |
| base_A | 0.026 | 0.024 | -0.001 | 0.111 | 0.111 | +0.000 | 0.165 | 0.165 | +0.000 | 0.207 | 0.207 | +0.000 |
| base_A_mean | 0.034 | 0.033 | -0.000 | 0.125 | 0.125 | +0.001 | 0.144 | 0.143 | -0.000 | 0.221 | 0.221 | -0.000 |
| inst_A | 0.028 | 0.029 | +0.000 | 0.111 | 0.108 | -0.002 | 0.169 | 0.169 | +0.000 | 0.208 | 0.207 | -0.001 |
| inst_A_mean | 0.031 | 0.035 | +0.004 | 0.121 | 0.125 | +0.004 | 0.152 | 0.144 | -0.008** | 0.215 | 0.223 | +0.008 |
| base_B | 0.022 | 0.023 | +0.001 | 0.100 | 0.100 | -0.001 | 0.179 | 0.180 | +0.000 | 0.204 | 0.204 | +0.000 |
| base_IUPAC | 0.033 | 0.033 | +0.000 | 0.133 | 0.133 | +0.000 | 0.137 | 0.137 | +0.000 | 0.228 | 0.228 | +0.000 |
| inst_IUPAC | 0.032 | 0.032 | +0.000 | 0.134 | 0.134 | +0.000 | 0.138 | 0.138 | -0.000 | 0.227 | 0.227 | +0.000 |

## 8. Flagged changes in the tables above (|delta| > 0.01, rank_pct > 0.003)

43 flagged cells (struct headline, added value, struct name-type deltas, namefam headline and deltas; the same cells are marked `**` above).

| table | row | metric | v1 | v2 | d |
|---|---|---|---|---|---|
| headline iso | inst_A_mean | rank_pct | 0.1507 | 0.1430 | -0.0076 |
| struct iso | inst_A_mean-letters_name [all] | rank_pct | 0.0148 | 0.0075 | -0.0073 |
| struct iso | inst_A_mean-letters_name [common] | nn_jaccard | -0.0123 | 0.0040 | +0.0163 |
| struct iso | inst_A_mean-letters_name [common] | rank_pct | 0.0109 | 0.0064 | -0.0045 |
| struct iso | inst_A_mean-letters_name [systematic] | rank_pct | 0.0162 | 0.0080 | -0.0082 |
| namefam headline pom | rand_A | nn_jaccard | 0.2193 | 0.2334 | +0.0141 |
| namefam headline pom | base_A | rank_pct | 0.0650 | 0.0613 | -0.0038 |
| namefam headline pom | base_A_mean | nn_jaccard | 0.3119 | 0.3273 | +0.0154 |
| namefam headline pom | inst_A | top5 | 0.3511 | 0.3615 | +0.0104 |
| namefam headline pom | inst_A | nn_jaccard | 0.2760 | 0.2868 | +0.0108 |
| namefam headline pom | inst_A_mean | nn_jaccard | 0.3153 | 0.3268 | +0.0115 |
| namefam headline pom | letters_name | nn_jaccard | 0.3094 | 0.3276 | +0.0181 |
| namefam headline pom | letters_iupac | nn_jaccard | 0.4496 | 0.4649 | +0.0153 |
| namefam headline pom | minilm_name | top5 | 0.3242 | 0.3139 | -0.0102 |
| namefam headline iso | base_A | rank_pct | 0.2162 | 0.2103 | -0.0059 |
| namefam headline iso | inst_A | rank_pct | 0.2239 | 0.2204 | -0.0035 |
| namefam headline iso | inst_A_mean | rank_pct | 0.2037 | 0.1991 | -0.0046 |
| namefam headline iso | letters_name | nn_jaccard | 0.1790 | 0.1915 | +0.0125 |
| namefam headline iso | letters_iupac | rank_pct | 0.1601 | 0.1556 | -0.0044 |
| namefam headline iso | minilm_name | rank_pct | 0.2441 | 0.2406 | -0.0035 |
| namefam headline iso | base_IUPAC | rank_pct | 0.1786 | 0.1744 | -0.0042 |
| namefam headline iso | chem_fp | rank_pct | 0.1419 | 0.1368 | -0.0052 |
| namefam pom | base_A_mean-letters_name [common] | top5 | -0.0034 | 0.0301 | +0.0335 |
| namefam pom | base_A_mean-letters_name [common] | rank_pct | 0.0054 | 0.0177 | +0.0123 |
| namefam pom | base_A_mean-letters_name [systematic] | top1 | 0.0005 | -0.0116 | -0.0121 |
| namefam pom | base_A_mean-letters_name [systematic] | top5 | -0.0021 | -0.0168 | -0.0147 |
| namefam pom | inst_A_mean-letters_name [common] | top1 | -0.0107 | 0.0148 | +0.0255 |
| namefam pom | inst_A_mean-letters_name [common] | top5 | 0.0164 | 0.0445 | +0.0281 |
| namefam pom | inst_A_mean-letters_name [common] | rank_pct | 0.0004 | 0.0098 | +0.0094 |
| namefam pom | inst_A_mean-letters_name [systematic] | top1 | 0.0056 | -0.0108 | -0.0164 |
| namefam pom | inst_A_mean-letters_name [systematic] | top5 | 0.0043 | -0.0100 | -0.0144 |
| namefam pom | inst_A_mean-letters_name [systematic] | nn_jaccard | 0.0011 | -0.0109 | -0.0120 |
| namefam iso | base_A_mean-letters_name [all] | nn_jaccard | -0.0073 | -0.0197 | -0.0123 |
| namefam iso | base_A_mean-letters_name [common] | nn_jaccard | -0.0044 | -0.0418 | -0.0374 |
| namefam iso | base_A_mean-letters_name [common] | rank_pct | -0.0057 | 0.0012 | +0.0069 |
| namefam iso | inst_A_mean-letters_name [all] | rank_pct | 0.0095 | 0.0050 | -0.0045 |
| namefam iso | inst_A_mean-letters_name [common] | top5 | -0.0078 | 0.0069 | +0.0148 |
| namefam iso | inst_A_mean-letters_name [common] | nn_jaccard | -0.0179 | -0.0391 | -0.0212 |
| namefam iso | inst_A_mean-letters_name [systematic] | rank_pct | 0.0128 | 0.0070 | -0.0058 |
| namefam added pom | letters_name+base_A_mean - letters_name@named | top1 | 0.0246 | 0.0428 | +0.0182 |
| namefam added pom | letters_name+base_A_mean - letters_name@named | nn_jaccard | 0.0298 | 0.0426 | +0.0128 |
| namefam added pom | letters_name+rand_A_mean - letters_name@named | top1 | 0.0055 | 0.0161 | +0.0106 |
| headline iso | inst_A_mean | rank_pct | 0.1523 | 0.1442 | -0.0080 |