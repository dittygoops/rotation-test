# Stage 1d summary: name-family + structure twin-free splits

Built from `results/s1d_perquery.parquet`. **Primary numbers: mean ± sd over namefam_s1..s4** (namefam_s0 is the split whose struct twin selected the layers), with the 5-split mean (s0..s4) in brackets, and `(struct s1..s4: x)` the mean over struct_s1..s4 from `results/s1c_perquery.parquet` for the same feature set and config (struct test sets are all molecules of that split, so for chem_fp, base_ID etc. they differ slightly from the named-only namefam sets). wproc k=256 at the published struct_s0-best layers (`results/s1b_best_layers.json`, not re-picked). Ranking is among all test molecules of the split. `rank_pct` = mean of (rank-1)/(n_test-1): **lower is better** (0 = always rank 1, ~0.5 = chance). `median_rank` = median half-rank (lower is better). `miss_overlap` = mean nn Jaccard over queries with rank > 1. Paired deltas are A minus B with a per-split bootstrap 95% CI (1,000 resamples, seed 0); `splits better` counts splits where A beats B (delta > 0, except rank_pct where delta < 0 is better), as `k/4 (k5/5)` over s1..s4 and over all five.

## 0. Split construction

Graph over the 4,963 named molecules. Edge: Tanimoto >= 0.7 (Morgan r2, 2048) or name cosine >= tau in the letters-only TF-IDF space (char_wb 1-4, min_df 2, sublinear tf, fit on all names, L2-normalised, before SVD). Components kept whole; test ~20%.

### 0a. tau table

| tau | components | largest component | largest % | % of molecules in singleton components |
|---|---|---|---|---|
| 0.4 | 128 | 4777 | 96.3% | 1.7% |
| 0.5 | 372 | 4399 | 88.6% | 5.5% |
| 0.6 | 951 | 3412 | 68.7% | 14.7% |
| 0.7 | 1669 | 1920 | 38.7% | 25.6% |

Rule (fixed in advance): lowest tau whose largest component is <= 10% of molecules (<= 496); none qualifies, so tau = 0.7 by the fallback. **Chosen tau = 0.7.** At the chosen tau the largest component holds 1,920 molecules (38.7%); it is always in train (it exceeds the 22% cap), so the test sets are drawn only from the smaller families.

### 0b. Example multi-member name families (5 per tau, up to 6 names each, random, seed 0)

**tau = 0.4**

- (family size 2) ethyl beta-d-glucopyranoside; 4-(2-propenyl)phenyl-beta-d-glucopyranoside
- (family size 2) 2,2,6,7-tetramethylbicyclo[4.3.0]nona-1(9),4-dien-8-one; 2,2,6,7-tetramethylbicyclo-[4.3.0]nona-4,9(1)-dien-8-ol
- (family size 2) fema 4394; fema 4395
- (family size 4) 2-methyl-5,7-dihydrofuro[3,4-d]pyrimidine; 2-methyl-5,7-dihydrothieno[3,4-d]pyrimidine; 2,7-dimethyl-5,7-dihydrofuro[3,4-d]pyrimidine; 2,5,7-trimethyl-5,7-dihydrofuro[3,4-d]pyrimidine
- (family size 2) (1,1'-bicyclohexyl)-4-one; [1,1'-bicyclopentyl]-2-yl 2-butenoate

**tau = 0.5**

- (family size 2) rhubafuran; rhubofix
- (family size 4399) ethyl 2-(methyldithio)propionate; 4-hydroxy-2,5-dimethylthiophen-3(2h)-one; 1,1-dimethyl-2-phenylethyl isobutyrate; 4-hydroxy-3,5-dimethoxybenzyl alcohol; 3,7-dimethyloctan-3-ol; ethyl salicylate
- (family size 2) dl-methionine; dl-threonine
- (family size 2) chromia; chromium(iii) picolinate
- (family size 2) ethanone, 1-(2,3,4,7,8,8a-hexahydro-3,6,8,8-tetramethyl-1h-3a,7-methanoazulen-5-yl)-; 1h-3a,7-methanoazulen-5(4h)-one, hexahydro-3,6,8,8-tetramethyl-

**tau = 0.6**

- (family size 22) 4,7-methano-1h-indenemethanol, octahydro-, acetate; 4,7-methano-1h-indenecarboxaldehyde, octahydro-; 4,7-methano-1h-indenemethanol, octahydro-; 3a,4,5,6,7,7a-hexahydromethoxydimethyl-4,7-methano-1h-indene; 4,7-methano-1h-inden-5-ol, octahydro-, 5-acetate; 3a,4,5,6,7,7a-hexahydro-4,7-methano-1h-inden-5-yl isobutyrate
- (family size 3) 1-(2-hydroxyphenyl)-3-(4-pyridinyl)-1-propanone; 1-(2-hydroxy-4-(2-methylpropoxy)phenyl)-3-(2-pyridinyl)-1-propanone; 1-(2-hydroxy-4-methoxyphenyl)-3-(2-pyridinyl)-1-propanone
- (family size 2) 4-cyclopentylpentanenitrile; 3-methyl-5-phenylpentanenitrile
- (family size 2) calcium 5-((s)-1,2-dihydroxyethyl)-3-hydroxy-4-oxo-4,5-dihydrofuran-2-olate; calcium;2-[(1s)-1,2-dihydroxyethyl]-3-hydroxy-5-oxo-2h-furan-4-olate;hydrate
- (family size 3) 3,5-dimethyl-4,5,6,7-tetrahydrobenzofuran; (+)-menthofuran; (+)-menthone

**tau = 0.7**

- (family size 3) 5-methyl-2-(methylthiomethyl)-2-hexenal; 4-methyl-2-(methylthiomethyl)-2-hexenal; 4-methyl-2-(methylthiomethyl)-2-pentenal
- (family size 2) 6-heptyl-5,6-dihydro-2h-pyran-2-one; massoia lactone
- (family size 3) zingerone; sodium ferulate; dehydrozingerone
- (family size 2) (2s,5s)-2,4,5-trimethyl-2,5-dihydro-1,3-oxazol-3-ium; (2r,5s)-2,4,5-trimethyl-2,5-dihydro-1,3-oxazole
- (family size 3) (+)-menthone; 3,5-dimethyl-4,5,6,7-tetrahydrobenzofuran; (+)-menthofuran

### 0c. Verification per seed

Name cosine here is in the all-names TF-IDF space used to build the graph. `struct median` is the same median max name cosine to train for the struct split of the same seed (named test molecules only).

| split | n_test | n_train | frac test Tanimoto >= 0.7 to train | frac test name cos >= tau to train | max Tanimoto | max name cos | median max name cos | struct median max name cos | frac common test | frac common train |
|---|---|---|---|---|---|---|---|---|---|---|
| namefam_s0 | 993 | 3970 | 0.000 | 0.000 | 0.697 | 0.699 | 0.566 | 0.701 | 0.284 | 0.257 |
| namefam_s1 | 993 | 3970 | 0.000 | 0.000 | 0.697 | 0.700 | 0.560 | 0.715 | 0.270 | 0.260 |
| namefam_s2 | 993 | 3970 | 0.000 | 0.000 | 0.697 | 0.700 | 0.567 | 0.714 | 0.283 | 0.257 |
| namefam_s3 | 993 | 3970 | 0.000 | 0.000 | 0.697 | 0.700 | 0.571 | 0.726 | 0.270 | 0.260 |
| namefam_s4 | 993 | 3970 | 0.000 | 0.000 | 0.697 | 0.700 | 0.572 | 0.714 | 0.309 | 0.250 |

Median `max_letters_cos` (train-fit letters_name vectoriser, the s1c definition), namefam vs struct: s0: 0.583 vs 0.705, s1: 0.580 vs 0.722, s2: 0.583 vs 0.720, s3: 0.589 vs 0.730, s4: 0.589 vs 0.720.

## 1. Headline (wproc k=256)

### 1a. pom target

| row | layer | top1 | top5 | rank_pct (lower better) | median rank | nn_jaccard | miss_overlap | n_test |
|---|---|---|---|---|---|---|---|---|
| rand_A | 1 | 0.108 ± 0.009 [5-split 0.107] (struct s1..s4: 0.207) | 0.277 ± 0.015 [5-split 0.277] (struct s1..s4: 0.491) | 0.090 ± 0.004 [5-split 0.089] (struct s1..s4: 0.051) | 22.8 ± 2.9 [5-split 21.8] (struct s1..s4: 5.5) | 0.233 ± 0.008 [5-split 0.229] (struct s1..s4: 0.340) | 0.140 ± 0.005 [5-split 0.136] (struct s1..s4: 0.168) | 993 |
| rand_A_mean | 0 | 0.122 ± 0.004 [5-split 0.122] (struct s1..s4: 0.229) | 0.311 ± 0.004 [5-split 0.313] (struct s1..s4: 0.531) | 0.076 ± 0.005 [5-split 0.075] (struct s1..s4: 0.035) | 17.0 ± 0.8 [5-split 16.6] (struct s1..s4: 4.8) | 0.249 ± 0.009 [5-split 0.248] (struct s1..s4: 0.372) | 0.145 ± 0.014 [5-split 0.143] (struct s1..s4: 0.185) | 993 |
| base_A | 8 | 0.138 ± 0.012 [5-split 0.139] (struct s1..s4: 0.233) | 0.363 ± 0.027 [5-split 0.365] (struct s1..s4: 0.531) | 0.061 ± 0.004 [5-split 0.061] (struct s1..s4: 0.035) | 12.0 ± 1.4 [5-split 12.0] (struct s1..s4: 4.8) | 0.291 ± 0.017 [5-split 0.287] (struct s1..s4: 0.381) | 0.177 ± 0.018 [5-split 0.171] (struct s1..s4: 0.193) | 993 |
| base_A_mean | 5 | 0.171 ± 0.014 [5-split 0.174] (struct s1..s4: 0.285) | 0.406 ± 0.017 [5-split 0.411] (struct s1..s4: 0.602) | 0.050 ± 0.006 [5-split 0.049] (struct s1..s4: 0.024) | 9.2 ± 1.0 [5-split 9.0] (struct s1..s4: 3.5) | 0.327 ± 0.017 [5-split 0.323] (struct s1..s4: 0.428) | 0.188 ± 0.015 [5-split 0.180] (struct s1..s4: 0.199) | 993 |
| inst_A | 8 | 0.136 ± 0.008 [5-split 0.136] (struct s1..s4: 0.235) | 0.362 ± 0.034 [5-split 0.363] (struct s1..s4: 0.531) | 0.064 ± 0.004 [5-split 0.063] (struct s1..s4: 0.036) | 12.0 ± 2.2 [5-split 12.0] (struct s1..s4: 4.8) | 0.287 ± 0.021 [5-split 0.281] (struct s1..s4: 0.382) | 0.174 ± 0.021 [5-split 0.168] (struct s1..s4: 0.193) | 993 |
| inst_A_mean | 6 | 0.174 ± 0.014 [5-split 0.172] (struct s1..s4: 0.295) | 0.414 ± 0.014 [5-split 0.417] (struct s1..s4: 0.610) | 0.047 ± 0.007 [5-split 0.046] (struct s1..s4: 0.025) | 8.8 ± 0.5 [5-split 8.6] (struct s1..s4: 3.5) | 0.327 ± 0.021 [5-split 0.318] (struct s1..s4: 0.435) | 0.185 ± 0.017 [5-split 0.176] (struct s1..s4: 0.200) | 993 |
| letters_name | - | 0.178 ± 0.013 [5-split 0.178] (struct s1..s4: 0.284) | 0.409 ± 0.006 [5-split 0.413] (struct s1..s4: 0.637) | 0.039 ± 0.003 [5-split 0.039] (struct s1..s4: 0.021) | 9.2 ± 0.5 [5-split 9.0] (struct s1..s4: 3.0) | 0.328 ± 0.011 [5-split 0.324] (struct s1..s4: 0.430) | 0.182 ± 0.015 [5-split 0.177] (struct s1..s4: 0.203) | 993 |
| letters_iupac | - | 0.316 ± 0.028 [5-split 0.313] (struct s1..s4: 0.413) | 0.611 ± 0.019 [5-split 0.613] (struct s1..s4: 0.770) | 0.013 ± 0.000 [5-split 0.013] (struct s1..s4: 0.006) | 3.0 ± 0.0 [5-split 3.0] (struct s1..s4: 2.0) | 0.465 ± 0.023 [5-split 0.457] (struct s1..s4: 0.547) | 0.218 ± 0.021 [5-split 0.208] (struct s1..s4: 0.229) | 983 |
| minilm_name | - | 0.131 ± 0.009 [5-split 0.131] (struct s1..s4: 0.251) | 0.314 ± 0.022 [5-split 0.315] (struct s1..s4: 0.533) | 0.080 ± 0.009 [5-split 0.080] (struct s1..s4: 0.041) | 16.5 ± 2.1 [5-split 16.4] (struct s1..s4: 4.5) | 0.266 ± 0.016 [5-split 0.263] (struct s1..s4: 0.384) | 0.156 ± 0.016 [5-split 0.152] (struct s1..s4: 0.178) | 993 |
| base_IUPAC | 8 | 0.274 ± 0.034 [5-split 0.271] (struct s1..s4: 0.352) | 0.596 ± 0.018 [5-split 0.596] (struct s1..s4: 0.718) | 0.017 ± 0.002 [5-split 0.017] (struct s1..s4: 0.009) | 3.5 ± 0.6 [5-split 3.6] (struct s1..s4: 2.0) | 0.424 ± 0.034 [5-split 0.416] (struct s1..s4: 0.496) | 0.207 ± 0.018 [5-split 0.199] (struct s1..s4: 0.223) | 983 |
| chem_fp | - | 0.579 ± 0.033 [5-split 0.581] (struct s1..s4: 0.638) | 0.868 ± 0.029 [5-split 0.871] (struct s1..s4: 0.920) | 0.003 ± 0.001 [5-split 0.003] (struct s1..s4: 0.002) | 1.0 ± 0.0 [5-split 1.0] (struct s1..s4: 1.0) | 0.688 ± 0.031 [5-split 0.685] (struct s1..s4: 0.736) | 0.261 ± 0.032 [5-split 0.249] (struct s1..s4: 0.270) | 993 |
| base_ID | 2 | 0.006 ± 0.003 [5-split 0.007] (struct s1..s4: 0.007) | 0.021 ± 0.002 [5-split 0.023] (struct s1..s4: 0.027) | 0.378 ± 0.006 [5-split 0.379] (struct s1..s4: 0.363) | 316.2 ± 11.7 [5-split 317.2] (struct s1..s4: 295.9) | 0.075 ± 0.006 [5-split 0.075] (struct s1..s4: 0.080) | 0.069 ± 0.006 [5-split 0.069] (struct s1..s4: 0.074) | 984 |
| letters_name (shuffled control) | - | 0.000 ± 0.001 [5-split 0.001] | 0.005 ± 0.002 [5-split 0.005] | 0.490 ± 0.018 [5-split 0.494] | 484.0 ± 18.5 [5-split 486.6] | 0.051 ± 0.001 [5-split 0.051] | 0.050 ± 0.001 [5-split 0.050] | 993 |
| base_A_mean (shuffled control) | 5 | 0.001 ± 0.001 [5-split 0.001] | 0.007 ± 0.005 [5-split 0.007] | 0.496 ± 0.008 [5-split 0.499] | 499.8 ± 10.0 [5-split 503.8] | 0.052 ± 0.003 [5-split 0.051] | 0.052 ± 0.003 [5-split 0.050] | 993 |

### 1b. iso target

| row | layer | top1 | top5 | rank_pct (lower better) | median rank | nn_jaccard | miss_overlap | n_test |
|---|---|---|---|---|---|---|---|---|
| rand_A | 1 | 0.013 ± 0.004 [5-split 0.012] (struct s1..s4: 0.028) | 0.053 ± 0.004 [5-split 0.053] (struct s1..s4: 0.099) | 0.259 ± 0.003 [5-split 0.259] (struct s1..s4: 0.189) | 152.8 ± 8.5 [5-split 154.0] (struct s1..s4: 85.8) | 0.129 ± 0.002 [5-split 0.129] (struct s1..s4: 0.189) | 0.118 ± 0.004 [5-split 0.119] (struct s1..s4: 0.165) | 993 |
| rand_A_mean | 0 | 0.016 ± 0.002 [5-split 0.016] (struct s1..s4: 0.030) | 0.059 ± 0.005 [5-split 0.058] (struct s1..s4: 0.111) | 0.243 ± 0.010 [5-split 0.243] (struct s1..s4: 0.171) | 135.8 ± 17.2 [5-split 135.7] (struct s1..s4: 70.0) | 0.141 ± 0.002 [5-split 0.141] (struct s1..s4: 0.202) | 0.127 ± 0.003 [5-split 0.127] (struct s1..s4: 0.177) | 993 |
| base_A | 11 | 0.017 ± 0.004 [5-split 0.016] (struct s1..s4: 0.022) | 0.064 ± 0.007 [5-split 0.063] (struct s1..s4: 0.110) | 0.210 ± 0.010 [5-split 0.213] (struct s1..s4: 0.163) | 99.9 ± 6.4 [5-split 103.9] (struct s1..s4: 65.5) | 0.168 ± 0.010 [5-split 0.165] (struct s1..s4: 0.207) | 0.154 ± 0.012 [5-split 0.151] (struct s1..s4: 0.189) | 993 |
| base_A_mean | 8 | 0.019 ± 0.003 [5-split 0.020] (struct s1..s4: 0.033) | 0.068 ± 0.010 [5-split 0.070] (struct s1..s4: 0.123) | 0.199 ± 0.010 [5-split 0.202] (struct s1..s4: 0.142) | 94.8 ± 6.4 [5-split 98.8] (struct s1..s4: 54.2) | 0.172 ± 0.011 [5-split 0.171] (struct s1..s4: 0.221) | 0.156 ± 0.011 [5-split 0.154] (struct s1..s4: 0.195) | 993 |
| inst_A | 9 | 0.017 ± 0.004 [5-split 0.016] (struct s1..s4: 0.028) | 0.064 ± 0.005 [5-split 0.063] (struct s1..s4: 0.107) | 0.220 ± 0.007 [5-split 0.223] (struct s1..s4: 0.166) | 105.0 ± 6.2 [5-split 111.4] (struct s1..s4: 68.5) | 0.164 ± 0.006 [5-split 0.162] (struct s1..s4: 0.209) | 0.150 ± 0.008 [5-split 0.148] (struct s1..s4: 0.186) | 993 |
| inst_A_mean | 8 | 0.020 ± 0.005 [5-split 0.021] (struct s1..s4: 0.035) | 0.069 ± 0.014 [5-split 0.070] (struct s1..s4: 0.124) | 0.199 ± 0.010 [5-split 0.202] (struct s1..s4: 0.143) | 93.8 ± 7.4 [5-split 97.6] (struct s1..s4: 52.7) | 0.170 ± 0.011 [5-split 0.170] (struct s1..s4: 0.224) | 0.153 ± 0.010 [5-split 0.152] (struct s1..s4: 0.196) | 993 |
| letters_name | - | 0.020 ± 0.005 [5-split 0.020] (struct s1..s4: 0.036) | 0.075 ± 0.009 [5-split 0.075] (struct s1..s4: 0.137) | 0.194 ± 0.010 [5-split 0.191] (struct s1..s4: 0.136) | 87.6 ± 8.0 [5-split 87.1] (struct s1..s4: 46.4) | 0.192 ± 0.018 [5-split 0.188] (struct s1..s4: 0.230) | 0.175 ± 0.019 [5-split 0.171] (struct s1..s4: 0.202) | 993 |
| letters_iupac | - | 0.025 ± 0.004 [5-split 0.026] (struct s1..s4: 0.043) | 0.100 ± 0.010 [5-split 0.100] (struct s1..s4: 0.157) | 0.156 ± 0.005 [5-split 0.156] (struct s1..s4: 0.114) | 61.2 ± 6.9 [5-split 61.6] (struct s1..s4: 37.6) | 0.219 ± 0.014 [5-split 0.215] (struct s1..s4: 0.258) | 0.199 ± 0.015 [5-split 0.195] (struct s1..s4: 0.225) | 983 |
| minilm_name | - | 0.014 ± 0.002 [5-split 0.013] (struct s1..s4: 0.024) | 0.053 ± 0.007 [5-split 0.052] (struct s1..s4: 0.101) | 0.241 ± 0.013 [5-split 0.242] (struct s1..s4: 0.174) | 137.5 ± 10.6 [5-split 140.5] (struct s1..s4: 70.6) | 0.148 ± 0.009 [5-split 0.145] (struct s1..s4: 0.197) | 0.136 ± 0.007 [5-split 0.134] (struct s1..s4: 0.177) | 993 |
| base_IUPAC | 12 | 0.024 ± 0.005 [5-split 0.024] (struct s1..s4: 0.033) | 0.096 ± 0.011 [5-split 0.096] (struct s1..s4: 0.135) | 0.174 ± 0.009 [5-split 0.176] (struct s1..s4: 0.137) | 71.4 ± 4.5 [5-split 73.1] (struct s1..s4: 49.8) | 0.191 ± 0.012 [5-split 0.188] (struct s1..s4: 0.230) | 0.171 ± 0.009 [5-split 0.168] (struct s1..s4: 0.204) | 983 |
| chem_fp | - | 0.031 ± 0.006 [5-split 0.031] (struct s1..s4: 0.043) | 0.129 ± 0.011 [5-split 0.127] (struct s1..s4: 0.167) | 0.137 ± 0.004 [5-split 0.138] (struct s1..s4: 0.104) | 50.0 ± 2.9 [5-split 51.0] (struct s1..s4: 32.8) | 0.221 ± 0.006 [5-split 0.219] (struct s1..s4: 0.265) | 0.196 ± 0.006 [5-split 0.194] (struct s1..s4: 0.232) | 993 |
| base_ID | 22 | 0.002 ± 0.002 [5-split 0.002] (struct s1..s4: 0.002) | 0.009 ± 0.003 [5-split 0.009] (struct s1..s4: 0.013) | 0.427 ± 0.011 [5-split 0.426] (struct s1..s4: 0.412) | 396.1 ± 17.5 [5-split 394.1] (struct s1..s4: 372.6) | 0.061 ± 0.004 [5-split 0.062] (struct s1..s4: 0.077) | 0.060 ± 0.003 [5-split 0.060] (struct s1..s4: 0.075) | 984 |
| letters_name (shuffled control) | - | 0.002 ± 0.001 [5-split 0.002] | 0.005 ± 0.002 [5-split 0.005] | 0.501 ± 0.024 [5-split 0.505] | 497.2 ± 36.1 [5-split 503.6] | 0.051 ± 0.007 [5-split 0.051] | 0.049 ± 0.006 [5-split 0.050] | 993 |
| base_A_mean (shuffled control) | 8 | 0.001 ± 0.001 [5-split 0.001] | 0.005 ± 0.002 [5-split 0.006] | 0.509 ± 0.012 [5-split 0.511] | 511.0 ± 23.3 [5-split 513.0] | 0.047 ± 0.004 [5-split 0.047] | 0.046 ± 0.003 [5-split 0.047] | 993 |

## 2a. Name type, pom target (wproc k=256; ranking among all test molecules)

### pom: common test names

| row | top1 | top5 | rank_pct (lower better) | median rank | nn_jaccard | miss_overlap | n (mean) |
|---|---|---|---|---|---|---|---|
| rand_A | 0.068 ± 0.005 [5-split 0.067] (struct s1..s4: 0.143) | 0.192 ± 0.028 [5-split 0.197] (struct s1..s4: 0.357) | 0.137 ± 0.010 [5-split 0.134] (struct s1..s4: 0.084) | 46.1 ± 9.9 [5-split 43.9] (struct s1..s4: 13.5) | 0.211 ± 0.008 [5-split 0.205] (struct s1..s4: 0.291) | 0.153 ± 0.012 [5-split 0.148] (struct s1..s4: 0.172) | 281 |
| rand_A_mean | 0.101 ± 0.018 [5-split 0.105] (struct s1..s4: 0.200) | 0.248 ± 0.021 [5-split 0.260] (struct s1..s4: 0.475) | 0.106 ± 0.011 [5-split 0.106] (struct s1..s4: 0.055) | 27.4 ± 5.8 [5-split 26.8] (struct s1..s4: 6.5) | 0.249 ± 0.027 [5-split 0.252] (struct s1..s4: 0.360) | 0.165 ± 0.039 [5-split 0.164] (struct s1..s4: 0.201) | 281 |
| base_A | 0.132 ± 0.020 [5-split 0.145] (struct s1..s4: 0.193) | 0.319 ± 0.028 [5-split 0.338] (struct s1..s4: 0.448) | 0.077 ± 0.007 [5-split 0.077] (struct s1..s4: 0.047) | 16.4 ± 1.6 [5-split 14.9] (struct s1..s4: 7.5) | 0.339 ± 0.027 [5-split 0.339] (struct s1..s4: 0.365) | 0.238 ± 0.047 [5-split 0.226] (struct s1..s4: 0.213) | 281 |
| base_A_mean | 0.152 ± 0.025 [5-split 0.165] (struct s1..s4: 0.272) | 0.351 ± 0.030 [5-split 0.366] (struct s1..s4: 0.546) | 0.075 ± 0.009 [5-split 0.071] (struct s1..s4: 0.042) | 14.8 ± 1.7 [5-split 13.7] (struct s1..s4: 4.6) | 0.362 ± 0.038 [5-split 0.362] (struct s1..s4: 0.441) | 0.247 ± 0.041 [5-split 0.235] (struct s1..s4: 0.232) | 281 |
| inst_A | 0.121 ± 0.020 [5-split 0.131] (struct s1..s4: 0.200) | 0.316 ± 0.032 [5-split 0.335] (struct s1..s4: 0.460) | 0.083 ± 0.010 [5-split 0.081] (struct s1..s4: 0.049) | 16.6 ± 2.1 [5-split 15.1] (struct s1..s4: 6.6) | 0.329 ± 0.033 [5-split 0.325] (struct s1..s4: 0.368) | 0.236 ± 0.053 [5-split 0.222] (struct s1..s4: 0.210) | 281 |
| inst_A_mean | 0.161 ± 0.025 [5-split 0.171] (struct s1..s4: 0.279) | 0.361 ± 0.019 [5-split 0.373] (struct s1..s4: 0.544) | 0.068 ± 0.008 [5-split 0.066] (struct s1..s4: 0.042) | 13.5 ± 1.9 [5-split 12.6] (struct s1..s4: 4.5) | 0.370 ± 0.044 [5-split 0.365] (struct s1..s4: 0.440) | 0.249 ± 0.047 [5-split 0.233] (struct s1..s4: 0.224) | 281 |
| letters_name | 0.145 ± 0.018 [5-split 0.153] (struct s1..s4: 0.202) | 0.316 ± 0.012 [5-split 0.322] (struct s1..s4: 0.496) | 0.057 ± 0.002 [5-split 0.058] (struct s1..s4: 0.036) | 16.8 ± 0.6 [5-split 16.2] (struct s1..s4: 5.8) | 0.344 ± 0.022 [5-split 0.344] (struct s1..s4: 0.377) | 0.233 ± 0.037 [5-split 0.225] (struct s1..s4: 0.220) | 281 |
| letters_iupac | 0.311 ± 0.042 [5-split 0.316] (struct s1..s4: 0.383) | 0.623 ± 0.018 [5-split 0.632] (struct s1..s4: 0.742) | 0.011 ± 0.001 [5-split 0.010] (struct s1..s4: 0.005) | 3.2 ± 0.5 [5-split 3.2] (struct s1..s4: 2.2) | 0.522 ± 0.039 [5-split 0.514] (struct s1..s4: 0.554) | 0.305 ± 0.059 [5-split 0.288] (struct s1..s4: 0.276) | 274 |
| minilm_name | 0.123 ± 0.015 [5-split 0.131] (struct s1..s4: 0.214) | 0.268 ± 0.015 [5-split 0.275] (struct s1..s4: 0.441) | 0.128 ± 0.021 [5-split 0.127] (struct s1..s4: 0.072) | 28.9 ± 7.0 [5-split 28.0] (struct s1..s4: 8.4) | 0.300 ± 0.033 [5-split 0.298] (struct s1..s4: 0.362) | 0.202 ± 0.037 [5-split 0.191] (struct s1..s4: 0.188) | 281 |
| base_IUPAC | 0.280 ± 0.034 [5-split 0.291] (struct s1..s4: 0.358) | 0.636 ± 0.035 [5-split 0.650] (struct s1..s4: 0.692) | 0.016 ± 0.003 [5-split 0.016] (struct s1..s4: 0.009) | 3.2 ± 0.5 [5-split 3.0] (struct s1..s4: 2.4) | 0.485 ± 0.036 [5-split 0.487] (struct s1..s4: 0.532) | 0.284 ± 0.054 [5-split 0.274] (struct s1..s4: 0.271) | 274 |
| chem_fp | 0.627 ± 0.052 [5-split 0.632] (struct s1..s4: 0.645) | 0.906 ± 0.027 [5-split 0.912] (struct s1..s4: 0.910) | 0.002 ± 0.001 [5-split 0.002] (struct s1..s4: 0.002) | 1.0 ± 0.0 [5-split 1.0] (struct s1..s4: 1.0) | 0.777 ± 0.014 [5-split 0.771] (struct s1..s4: 0.767) | 0.393 ± 0.081 [5-split 0.371] (struct s1..s4: 0.342) | 281 |
| base_ID | 0.010 ± 0.005 [5-split 0.012] (struct s1..s4: 0.011) | 0.024 ± 0.002 [5-split 0.029] (struct s1..s4: 0.035) | 0.367 ± 0.015 [5-split 0.359] (struct s1..s4: 0.343) | 294.9 ± 27.2 [5-split 288.1] (struct s1..s4: 254.6) | 0.094 ± 0.014 [5-split 0.094] (struct s1..s4: 0.091) | 0.085 ± 0.015 [5-split 0.083] (struct s1..s4: 0.081) | 275 |

### pom: systematic test names

| row | top1 | top5 | rank_pct (lower better) | median rank | nn_jaccard | miss_overlap | n (mean) |
|---|---|---|---|---|---|---|---|
| rand_A | 0.124 ± 0.011 [5-split 0.122] (struct s1..s4: 0.229) | 0.310 ± 0.014 [5-split 0.308] (struct s1..s4: 0.539) | 0.072 ± 0.003 [5-split 0.071] (struct s1..s4: 0.039) | 16.8 ± 2.1 [5-split 16.4] (struct s1..s4: 4.8) | 0.242 ± 0.012 [5-split 0.238] (struct s1..s4: 0.358) | 0.135 ± 0.005 [5-split 0.131] (struct s1..s4: 0.167) | 712 |
| rand_A_mean | 0.130 ± 0.003 [5-split 0.129] (struct s1..s4: 0.240) | 0.335 ± 0.004 [5-split 0.334] (struct s1..s4: 0.550) | 0.065 ± 0.005 [5-split 0.063] (struct s1..s4: 0.028) | 14.8 ± 1.0 [5-split 14.6] (struct s1..s4: 4.2) | 0.249 ± 0.003 [5-split 0.246] (struct s1..s4: 0.375) | 0.137 ± 0.005 [5-split 0.135] (struct s1..s4: 0.179) | 712 |
| base_A | 0.141 ± 0.016 [5-split 0.138] (struct s1..s4: 0.247) | 0.381 ± 0.031 [5-split 0.376] (struct s1..s4: 0.561) | 0.055 ± 0.007 [5-split 0.055] (struct s1..s4: 0.030) | 10.5 ± 1.7 [5-split 10.8] (struct s1..s4: 4.2) | 0.273 ± 0.019 [5-split 0.266] (struct s1..s4: 0.387) | 0.153 ± 0.008 [5-split 0.149] (struct s1..s4: 0.186) | 712 |
| base_A_mean | 0.179 ± 0.010 [5-split 0.178] (struct s1..s4: 0.289) | 0.427 ± 0.017 [5-split 0.428] (struct s1..s4: 0.621) | 0.041 ± 0.008 [5-split 0.040] (struct s1..s4: 0.018) | 8.0 ± 0.8 [5-split 7.8] (struct s1..s4: 3.2) | 0.313 ± 0.012 [5-split 0.308] (struct s1..s4: 0.423) | 0.164 ± 0.006 [5-split 0.158] (struct s1..s4: 0.188) | 712 |
| inst_A | 0.143 ± 0.013 [5-split 0.138] (struct s1..s4: 0.247) | 0.380 ± 0.038 [5-split 0.375] (struct s1..s4: 0.557) | 0.056 ± 0.006 [5-split 0.056] (struct s1..s4: 0.031) | 11.0 ± 2.2 [5-split 11.4] (struct s1..s4: 4.2) | 0.270 ± 0.020 [5-split 0.264] (struct s1..s4: 0.387) | 0.149 ± 0.011 [5-split 0.146] (struct s1..s4: 0.186) | 712 |
| inst_A_mean | 0.180 ± 0.011 [5-split 0.173] (struct s1..s4: 0.300) | 0.436 ± 0.016 [5-split 0.434] (struct s1..s4: 0.633) | 0.040 ± 0.008 [5-split 0.038] (struct s1..s4: 0.019) | 7.8 ± 0.5 [5-split 7.8] (struct s1..s4: 3.0) | 0.309 ± 0.015 [5-split 0.299] (struct s1..s4: 0.434) | 0.158 ± 0.009 [5-split 0.153] (struct s1..s4: 0.191) | 712 |
| letters_name | 0.191 ± 0.013 [5-split 0.188] (struct s1..s4: 0.313) | 0.446 ± 0.008 [5-split 0.449] (struct s1..s4: 0.686) | 0.031 ± 0.003 [5-split 0.031] (struct s1..s4: 0.015) | 7.2 ± 0.5 [5-split 7.2] (struct s1..s4: 3.0) | 0.321 ± 0.008 [5-split 0.315] (struct s1..s4: 0.448) | 0.160 ± 0.007 [5-split 0.157] (struct s1..s4: 0.197) | 712 |
| letters_iupac | 0.317 ± 0.025 [5-split 0.312] (struct s1..s4: 0.425) | 0.607 ± 0.029 [5-split 0.606] (struct s1..s4: 0.780) | 0.014 ± 0.001 [5-split 0.014] (struct s1..s4: 0.006) | 3.2 ± 0.5 [5-split 3.2] (struct s1..s4: 2.0) | 0.442 ± 0.026 [5-split 0.434] (struct s1..s4: 0.546) | 0.183 ± 0.013 [5-split 0.177] (struct s1..s4: 0.211) | 709 |
| minilm_name | 0.133 ± 0.008 [5-split 0.131] (struct s1..s4: 0.264) | 0.332 ± 0.027 [5-split 0.330] (struct s1..s4: 0.565) | 0.061 ± 0.006 [5-split 0.062] (struct s1..s4: 0.030) | 14.0 ± 1.6 [5-split 14.0] (struct s1..s4: 4.0) | 0.252 ± 0.012 [5-split 0.249] (struct s1..s4: 0.392) | 0.137 ± 0.008 [5-split 0.136] (struct s1..s4: 0.174) | 712 |
| base_IUPAC | 0.271 ± 0.038 [5-split 0.264] (struct s1..s4: 0.349) | 0.581 ± 0.024 [5-split 0.576] (struct s1..s4: 0.727) | 0.017 ± 0.002 [5-split 0.017] (struct s1..s4: 0.009) | 4.0 ± 0.8 [5-split 4.0] (struct s1..s4: 2.2) | 0.401 ± 0.038 [5-split 0.389] (struct s1..s4: 0.483) | 0.177 ± 0.009 [5-split 0.170] (struct s1..s4: 0.205) | 709 |
| chem_fp | 0.560 ± 0.037 [5-split 0.561] (struct s1..s4: 0.635) | 0.854 ± 0.036 [5-split 0.855] (struct s1..s4: 0.924) | 0.003 ± 0.001 [5-split 0.003] (struct s1..s4: 0.002) | 1.0 ± 0.0 [5-split 1.0] (struct s1..s4: 1.0) | 0.654 ± 0.038 [5-split 0.651] (struct s1..s4: 0.725) | 0.214 ± 0.021 [5-split 0.207] (struct s1..s4: 0.247) | 712 |
| base_ID | 0.004 ± 0.003 [5-split 0.005] (struct s1..s4: 0.006) | 0.019 ± 0.003 [5-split 0.020] (struct s1..s4: 0.024) | 0.383 ± 0.010 [5-split 0.386] (struct s1..s4: 0.371) | 327.8 ± 16.4 [5-split 332.4] (struct s1..s4: 311.2) | 0.067 ± 0.008 [5-split 0.068] (struct s1..s4: 0.076) | 0.064 ± 0.008 [5-split 0.064] (struct s1..s4: 0.071) | 710 |

## 2b. Name type, iso target (wproc k=256; ranking among all test molecules)

### iso: common test names

| row | top1 | top5 | rank_pct (lower better) | median rank | nn_jaccard | miss_overlap | n (mean) |
|---|---|---|---|---|---|---|---|
| rand_A | 0.013 ± 0.007 [5-split 0.010] (struct s1..s4: 0.020) | 0.045 ± 0.017 [5-split 0.046] (struct s1..s4: 0.080) | 0.285 ± 0.014 [5-split 0.285] (struct s1..s4: 0.217) | 172.7 ± 18.9 [5-split 178.2] (struct s1..s4: 106.8) | 0.120 ± 0.013 [5-split 0.122] (struct s1..s4: 0.174) | 0.109 ± 0.010 [5-split 0.112] (struct s1..s4: 0.158) | 281 |
| rand_A_mean | 0.022 ± 0.008 [5-split 0.022] (struct s1..s4: 0.030) | 0.063 ± 0.017 [5-split 0.064] (struct s1..s4: 0.104) | 0.265 ± 0.014 [5-split 0.264] (struct s1..s4: 0.181) | 140.4 ± 33.0 [5-split 140.2] (struct s1..s4: 70.5) | 0.155 ± 0.010 [5-split 0.156] (struct s1..s4: 0.213) | 0.136 ± 0.010 [5-split 0.137] (struct s1..s4: 0.189) | 281 |
| base_A | 0.017 ± 0.003 [5-split 0.016] (struct s1..s4: 0.022) | 0.067 ± 0.007 [5-split 0.072] (struct s1..s4: 0.105) | 0.215 ± 0.018 [5-split 0.214] (struct s1..s4: 0.162) | 94.4 ± 26.4 [5-split 94.1] (struct s1..s4: 64.4) | 0.206 ± 0.040 [5-split 0.201] (struct s1..s4: 0.218) | 0.193 ± 0.039 [5-split 0.187] (struct s1..s4: 0.200) | 281 |
| base_A_mean | 0.028 ± 0.009 [5-split 0.030] (struct s1..s4: 0.043) | 0.081 ± 0.009 [5-split 0.091] (struct s1..s4: 0.133) | 0.208 ± 0.011 [5-split 0.209] (struct s1..s4: 0.141) | 85.2 ± 29.1 [5-split 87.7] (struct s1..s4: 46.6) | 0.203 ± 0.029 [5-split 0.203] (struct s1..s4: 0.251) | 0.180 ± 0.034 [5-split 0.179] (struct s1..s4: 0.218) | 281 |
| inst_A | 0.017 ± 0.002 [5-split 0.017] (struct s1..s4: 0.032) | 0.059 ± 0.008 [5-split 0.062] (struct s1..s4: 0.105) | 0.228 ± 0.010 [5-split 0.226] (struct s1..s4: 0.170) | 102.8 ± 24.5 [5-split 102.9] (struct s1..s4: 71.0) | 0.197 ± 0.032 [5-split 0.193] (struct s1..s4: 0.224) | 0.183 ± 0.032 [5-split 0.179] (struct s1..s4: 0.199) | 281 |
| inst_A_mean | 0.032 ± 0.012 [5-split 0.034] (struct s1..s4: 0.044) | 0.087 ± 0.011 [5-split 0.094] (struct s1..s4: 0.134) | 0.206 ± 0.010 [5-split 0.207] (struct s1..s4: 0.143) | 83.4 ± 22.2 [5-split 87.0] (struct s1..s4: 44.6) | 0.205 ± 0.021 [5-split 0.204] (struct s1..s4: 0.252) | 0.179 ± 0.027 [5-split 0.177] (struct s1..s4: 0.217) | 281 |
| letters_name | 0.025 ± 0.013 [5-split 0.024] (struct s1..s4: 0.036) | 0.081 ± 0.016 [5-split 0.079] (struct s1..s4: 0.143) | 0.204 ± 0.019 [5-split 0.201] (struct s1..s4: 0.138) | 89.4 ± 30.7 [5-split 86.5] (struct s1..s4: 42.4) | 0.243 ± 0.046 [5-split 0.234] (struct s1..s4: 0.245) | 0.223 ± 0.050 [5-split 0.215] (struct s1..s4: 0.217) | 281 |
| letters_iupac | 0.029 ± 0.006 [5-split 0.032] (struct s1..s4: 0.043) | 0.104 ± 0.018 [5-split 0.105] (struct s1..s4: 0.150) | 0.140 ± 0.007 [5-split 0.139] (struct s1..s4: 0.103) | 47.6 ± 8.4 [5-split 46.5] (struct s1..s4: 31.2) | 0.280 ± 0.046 [5-split 0.273] (struct s1..s4: 0.289) | 0.258 ± 0.047 [5-split 0.249] (struct s1..s4: 0.258) | 274 |
| minilm_name | 0.011 ± 0.006 [5-split 0.010] (struct s1..s4: 0.021) | 0.040 ± 0.009 [5-split 0.040] (struct s1..s4: 0.086) | 0.267 ± 0.023 [5-split 0.268] (struct s1..s4: 0.186) | 158.5 ± 23.6 [5-split 163.4] (struct s1..s4: 85.9) | 0.162 ± 0.026 [5-split 0.154] (struct s1..s4: 0.195) | 0.153 ± 0.024 [5-split 0.145] (struct s1..s4: 0.178) | 281 |
| base_IUPAC | 0.022 ± 0.009 [5-split 0.021] (struct s1..s4: 0.032) | 0.086 ± 0.008 [5-split 0.091] (struct s1..s4: 0.137) | 0.154 ± 0.010 [5-split 0.155] (struct s1..s4: 0.122) | 52.9 ± 6.2 [5-split 54.8] (struct s1..s4: 41.6) | 0.229 ± 0.025 [5-split 0.222] (struct s1..s4: 0.250) | 0.212 ± 0.025 [5-split 0.205] (struct s1..s4: 0.225) | 274 |
| chem_fp | 0.035 ± 0.006 [5-split 0.038] (struct s1..s4: 0.051) | 0.137 ± 0.017 [5-split 0.137] (struct s1..s4: 0.186) | 0.129 ± 0.015 [5-split 0.129] (struct s1..s4: 0.097) | 43.0 ± 8.3 [5-split 41.7] (struct s1..s4: 23.5) | 0.255 ± 0.023 [5-split 0.251] (struct s1..s4: 0.295) | 0.227 ± 0.022 [5-split 0.222] (struct s1..s4: 0.257) | 281 |
| base_ID | 0.002 ± 0.004 [5-split 0.003] (struct s1..s4: 0.002) | 0.008 ± 0.006 [5-split 0.009] (struct s1..s4: 0.010) | 0.397 ± 0.013 [5-split 0.394] (struct s1..s4: 0.401) | 356.2 ± 33.9 [5-split 352.4] (struct s1..s4: 355.0) | 0.068 ± 0.013 [5-split 0.070] (struct s1..s4: 0.077) | 0.066 ± 0.010 [5-split 0.067] (struct s1..s4: 0.075) | 275 |

### iso: systematic test names

| row | top1 | top5 | rank_pct (lower better) | median rank | nn_jaccard | miss_overlap | n (mean) |
|---|---|---|---|---|---|---|---|
| rand_A | 0.012 ± 0.003 [5-split 0.013] (struct s1..s4: 0.031) | 0.056 ± 0.009 [5-split 0.056] (struct s1..s4: 0.105) | 0.249 ± 0.006 [5-split 0.249] (struct s1..s4: 0.179) | 141.4 ± 10.8 [5-split 141.2] (struct s1..s4: 79.8) | 0.132 ± 0.003 [5-split 0.132] (struct s1..s4: 0.193) | 0.121 ± 0.004 [5-split 0.121] (struct s1..s4: 0.167) | 712 |
| rand_A_mean | 0.014 ± 0.005 [5-split 0.014] (struct s1..s4: 0.030) | 0.058 ± 0.013 [5-split 0.056] (struct s1..s4: 0.113) | 0.234 ± 0.010 [5-split 0.235] (struct s1..s4: 0.168) | 133.8 ± 11.2 [5-split 133.8] (struct s1..s4: 70.1) | 0.135 ± 0.005 [5-split 0.135] (struct s1..s4: 0.198) | 0.123 ± 0.001 [5-split 0.123] (struct s1..s4: 0.173) | 712 |
| base_A | 0.017 ± 0.006 [5-split 0.016] (struct s1..s4: 0.022) | 0.063 ± 0.011 [5-split 0.059] (struct s1..s4: 0.113) | 0.208 ± 0.010 [5-split 0.212] (struct s1..s4: 0.163) | 101.1 ± 9.4 [5-split 108.3] (struct s1..s4: 67.2) | 0.153 ± 0.004 [5-split 0.151] (struct s1..s4: 0.203) | 0.138 ± 0.007 [5-split 0.137] (struct s1..s4: 0.186) | 712 |
| base_A_mean | 0.016 ± 0.004 [5-split 0.017] (struct s1..s4: 0.030) | 0.063 ± 0.012 [5-split 0.062] (struct s1..s4: 0.119) | 0.195 ± 0.012 [5-split 0.199] (struct s1..s4: 0.143) | 98.2 ± 5.4 [5-split 102.8] (struct s1..s4: 55.8) | 0.159 ± 0.009 [5-split 0.158] (struct s1..s4: 0.211) | 0.146 ± 0.009 [5-split 0.144] (struct s1..s4: 0.187) | 712 |
| inst_A | 0.016 ± 0.006 [5-split 0.016] (struct s1..s4: 0.027) | 0.066 ± 0.008 [5-split 0.063] (struct s1..s4: 0.108) | 0.217 ± 0.009 [5-split 0.222] (struct s1..s4: 0.165) | 106.8 ± 7.5 [5-split 114.8] (struct s1..s4: 68.5) | 0.151 ± 0.010 [5-split 0.149] (struct s1..s4: 0.204) | 0.136 ± 0.009 [5-split 0.135] (struct s1..s4: 0.182) | 712 |
| inst_A_mean | 0.016 ± 0.004 [5-split 0.016] (struct s1..s4: 0.032) | 0.062 ± 0.017 [5-split 0.060] (struct s1..s4: 0.120) | 0.196 ± 0.013 [5-split 0.200] (struct s1..s4: 0.143) | 95.0 ± 6.1 [5-split 100.2] (struct s1..s4: 55.1) | 0.156 ± 0.010 [5-split 0.156] (struct s1..s4: 0.214) | 0.143 ± 0.008 [5-split 0.142] (struct s1..s4: 0.188) | 712 |
| letters_name | 0.019 ± 0.006 [5-split 0.018] (struct s1..s4: 0.036) | 0.072 ± 0.009 [5-split 0.073] (struct s1..s4: 0.136) | 0.190 ± 0.008 [5-split 0.188] (struct s1..s4: 0.135) | 88.3 ± 6.0 [5-split 88.2] (struct s1..s4: 48.4) | 0.171 ± 0.014 [5-split 0.169] (struct s1..s4: 0.226) | 0.155 ± 0.010 [5-split 0.154] (struct s1..s4: 0.197) | 712 |
| letters_iupac | 0.023 ± 0.005 [5-split 0.023] (struct s1..s4: 0.043) | 0.098 ± 0.011 [5-split 0.098] (struct s1..s4: 0.159) | 0.162 ± 0.007 [5-split 0.163] (struct s1..s4: 0.118) | 68.2 ± 7.6 [5-split 70.0] (struct s1..s4: 41.5) | 0.195 ± 0.009 [5-split 0.193] (struct s1..s4: 0.247) | 0.176 ± 0.006 [5-split 0.174] (struct s1..s4: 0.213) | 709 |
| minilm_name | 0.015 ± 0.001 [5-split 0.014] (struct s1..s4: 0.026) | 0.058 ± 0.012 [5-split 0.057] (struct s1..s4: 0.105) | 0.230 ± 0.009 [5-split 0.232] (struct s1..s4: 0.170) | 130.6 ± 9.8 [5-split 131.7] (struct s1..s4: 69.0) | 0.142 ± 0.002 [5-split 0.141] (struct s1..s4: 0.198) | 0.129 ± 0.001 [5-split 0.129] (struct s1..s4: 0.177) | 712 |
| base_IUPAC | 0.025 ± 0.004 [5-split 0.025] (struct s1..s4: 0.034) | 0.100 ± 0.015 [5-split 0.098] (struct s1..s4: 0.135) | 0.182 ± 0.011 [5-split 0.184] (struct s1..s4: 0.142) | 80.8 ± 5.9 [5-split 82.2] (struct s1..s4: 53.6) | 0.176 ± 0.014 [5-split 0.175] (struct s1..s4: 0.223) | 0.155 ± 0.011 [5-split 0.154] (struct s1..s4: 0.196) | 709 |
| chem_fp | 0.029 ± 0.009 [5-split 0.028] (struct s1..s4: 0.039) | 0.125 ± 0.013 [5-split 0.122] (struct s1..s4: 0.161) | 0.140 ± 0.004 [5-split 0.142] (struct s1..s4: 0.107) | 56.2 ± 5.0 [5-split 57.8] (struct s1..s4: 37.9) | 0.207 ± 0.016 [5-split 0.207] (struct s1..s4: 0.254) | 0.183 ± 0.012 [5-split 0.184] (struct s1..s4: 0.224) | 712 |
| base_ID | 0.001 ± 0.002 [5-split 0.002] (struct s1..s4: 0.002) | 0.009 ± 0.003 [5-split 0.009] (struct s1..s4: 0.013) | 0.438 ± 0.016 [5-split 0.438] (struct s1..s4: 0.416) | 409.9 ± 24.4 [5-split 407.8] (struct s1..s4: 378.9) | 0.059 ± 0.002 [5-split 0.059] (struct s1..s4: 0.076) | 0.057 ± 0.002 [5-split 0.058] (struct s1..s4: 0.074) | 710 |

## 2c. Paired deltas against letters_name (wproc k=256)

Delta = A minus letters_name. rank_pct: negative favours A.

### pom: base_A_mean minus letters_name

| subset | metric | mean ± sd [5-split] | splits better (s1..s4, all 5) | s0 | s1 | s2 | s3 | s4 | struct s1..s4 mean |
|---|---|---|---|---|---|---|---|---|---|
| all | top1 | -0.007 ± 0.013 [5-split -0.004] | 1/4 (2/5) | +0.008 [-0.016, +0.033] | -0.009 [-0.033, +0.016] | -0.022 [-0.046, +0.003] | +0.010 [-0.014, +0.035] | -0.005 [-0.032, +0.020] | +0.001 |
| all | top5 | -0.004 ± 0.015 [5-split -0.002] | 1/4 (2/5) | +0.005 [-0.027, +0.038] | -0.022 [-0.054, +0.008] | -0.003 [-0.033, +0.029] | -0.004 [-0.034, +0.026] | +0.014 [-0.018, +0.044] | -0.034 |
| all | rank_pct | 0.012 ± 0.005 [5-split 0.010] | 0/4 (0/5) | +0.001 [-0.005, +0.007] | +0.014 [+0.008, +0.020] | +0.012 [+0.006, +0.019] | +0.015 [+0.009, +0.022] | +0.005 [-0.001, +0.011] | +0.003 |
| all | nn_jaccard | -0.000 ± 0.012 [5-split -0.000] | 2/4 (2/5) | -0.001 [-0.025, +0.024] | -0.012 [-0.036, +0.012] | -0.008 [-0.033, +0.014] | +0.011 [-0.014, +0.036] | +0.008 [-0.017, +0.033] | -0.002 |
| common | top1 | 0.007 ± 0.023 [5-split 0.012] | 3/4 (4/5) | +0.032 [-0.007, +0.078] | +0.004 [-0.034, +0.041] | -0.025 [-0.071, +0.021] | +0.022 [-0.019, +0.063] | +0.026 [-0.013, +0.065] | +0.070 |
| common | top5 | 0.036 ± 0.034 [5-split 0.044] | 3/4 (4/5) | +0.078 [+0.021, +0.131] | +0.000 [-0.056, +0.056] | +0.014 [-0.039, +0.075] | +0.060 [+0.011, +0.112] | +0.068 [+0.016, +0.121] | +0.050 |
| common | rank_pct | 0.018 ± 0.008 [5-split 0.013] | 0/4 (1/5) | -0.007 [-0.021, +0.006] | +0.026 [+0.011, +0.042] | +0.021 [+0.007, +0.035] | +0.016 [-0.001, +0.035] | +0.008 [-0.005, +0.023] | +0.005 |
| common | nn_jaccard | 0.017 ± 0.019 [5-split 0.018] | 3/4 (4/5) | +0.019 [-0.023, +0.065] | +0.012 [-0.027, +0.051] | -0.005 [-0.048, +0.041] | +0.022 [-0.022, +0.065] | +0.041 [+0.003, +0.080] | +0.064 |
| systematic | top1 | -0.012 ± 0.012 [5-split -0.010] | 1/4 (1/5) | -0.001 [-0.032, +0.031] | -0.014 [-0.044, +0.019] | -0.021 [-0.052, +0.010] | +0.006 [-0.025, +0.035] | -0.019 [-0.050, +0.010] | -0.024 |
| systematic | top5 | -0.019 ± 0.011 [5-split -0.020] | 0/4 (0/5) | -0.024 [-0.063, +0.017] | -0.030 [-0.066, +0.008] | -0.010 [-0.042, +0.028] | -0.028 [-0.061, +0.010] | -0.010 [-0.048, +0.028] | -0.065 |
| systematic | rank_pct | 0.009 ± 0.005 [5-split 0.008] | 0/4 (0/5) | +0.005 [-0.001, +0.010] | +0.009 [+0.004, +0.015] | +0.009 [+0.002, +0.016] | +0.015 [+0.008, +0.022] | +0.003 [-0.002, +0.008] | +0.003 |
| systematic | nn_jaccard | -0.008 ± 0.012 [5-split -0.008] | 1/4 (1/5) | -0.009 [-0.040, +0.023] | -0.021 [-0.049, +0.009] | -0.010 [-0.041, +0.020] | +0.008 [-0.021, +0.037] | -0.007 [-0.037, +0.024] | -0.025 |

### pom: inst_A_mean minus letters_name

| subset | metric | mean ± sd [5-split] | splits better (s1..s4, all 5) | s0 | s1 | s2 | s3 | s4 | struct s1..s4 mean |
|---|---|---|---|---|---|---|---|---|---|
| all | top1 | -0.004 ± 0.011 [5-split -0.005] | 2/4 (2/5) | -0.013 [-0.038, +0.012] | -0.006 [-0.028, +0.018] | -0.018 [-0.045, +0.009] | +0.006 [-0.020, +0.031] | +0.004 [-0.023, +0.031] | +0.010 |
| all | top5 | 0.005 ± 0.015 [5-split 0.004] | 3/4 (3/5) | +0.000 [-0.034, +0.033] | -0.017 [-0.051, +0.014] | +0.010 [-0.020, +0.041] | +0.016 [-0.015, +0.046] | +0.011 [-0.021, +0.041] | -0.026 |
| all | rank_pct | 0.009 ± 0.005 [5-split 0.007] | 0/4 (0/5) | +0.001 [-0.005, +0.007] | +0.010 [+0.004, +0.016] | +0.011 [+0.005, +0.018] | +0.013 [+0.007, +0.019] | +0.001 [-0.004, +0.007] | +0.004 |
| all | nn_jaccard | -0.001 ± 0.012 [5-split -0.006] | 2/4 (2/5) | -0.025 [-0.049, +0.001] | -0.015 [-0.039, +0.008] | -0.003 [-0.028, +0.026] | +0.001 [-0.024, +0.027] | +0.015 [-0.011, +0.039] | +0.006 |
| common | top1 | 0.016 ± 0.021 [5-split 0.018] | 3/4 (4/5) | +0.025 [-0.025, +0.075] | +0.011 [-0.030, +0.052] | -0.011 [-0.060, +0.039] | +0.026 [-0.026, +0.075] | +0.039 [+0.000, +0.078] | +0.077 |
| common | top5 | 0.045 ± 0.026 [5-split 0.051] | 4/4 (5/5) | +0.074 [+0.021, +0.135] | +0.022 [-0.037, +0.082] | +0.025 [-0.032, +0.082] | +0.075 [+0.019, +0.134] | +0.059 [+0.010, +0.107] | +0.048 |
| common | rank_pct | 0.011 ± 0.007 [5-split 0.008] | 0/4 (1/5) | -0.003 [-0.019, +0.013] | +0.015 [+0.001, +0.030] | +0.016 [+0.001, +0.032] | +0.010 [-0.003, +0.026] | +0.002 [-0.011, +0.015] | +0.005 |
| common | nn_jaccard | 0.026 ± 0.023 [5-split 0.021] | 4/4 (4/5) | -0.001 [-0.052, +0.048] | +0.019 [-0.023, +0.063] | +0.007 [-0.038, +0.054] | +0.019 [-0.037, +0.069] | +0.060 [+0.023, +0.098] | +0.063 |
| systematic | top1 | -0.012 ± 0.008 [5-split -0.015] | 0/4 (0/5) | -0.028 [-0.059, +0.003] | -0.012 [-0.043, +0.015] | -0.021 [-0.052, +0.010] | -0.001 [-0.033, +0.029] | -0.012 [-0.044, +0.020] | -0.013 |
| systematic | top5 | -0.011 ± 0.015 [5-split -0.015] | 1/4 (1/5) | -0.030 [-0.070, +0.010] | -0.032 [-0.069, +0.006] | +0.004 [-0.028, +0.041] | -0.006 [-0.041, +0.029] | -0.010 [-0.050, +0.028] | -0.053 |
| systematic | rank_pct | 0.008 ± 0.005 [5-split 0.007] | 0/4 (0/5) | +0.003 [-0.003, +0.008] | +0.008 [+0.003, +0.014] | +0.009 [+0.003, +0.016] | +0.014 [+0.008, +0.020] | +0.001 [-0.005, +0.007] | +0.003 |
| systematic | nn_jaccard | -0.012 ± 0.011 [5-split -0.016] | 0/4 (0/5) | -0.035 [-0.063, -0.004] | -0.028 [-0.057, -0.001] | -0.007 [-0.037, +0.023] | -0.006 [-0.037, +0.025] | -0.006 [-0.038, +0.026] | -0.014 |

### iso: base_A_mean minus letters_name

| subset | metric | mean ± sd [5-split] | splits better (s1..s4, all 5) | s0 | s1 | s2 | s3 | s4 | struct s1..s4 mean |
|---|---|---|---|---|---|---|---|---|---|
| all | top1 | -0.001 ± 0.004 [5-split 0.001] | 2/4 (3/5) | +0.008 [-0.002, +0.019] | -0.005 [-0.016, +0.006] | +0.002 [-0.009, +0.013] | -0.005 [-0.015, +0.006] | +0.003 [-0.005, +0.012] | -0.003 |
| all | top5 | -0.006 ± 0.009 [5-split -0.005] | 1/4 (2/5) | +0.002 [-0.017, +0.021] | -0.010 [-0.027, +0.007] | +0.000 [-0.017, +0.019] | -0.017 [-0.033, -0.001] | +0.002 [-0.014, +0.019] | -0.015 |
| all | rank_pct | 0.005 ± 0.003 [5-split 0.010] | 0/4 (0/5) | +0.033 [+0.020, +0.045] | +0.009 [-0.003, +0.021] | +0.002 [-0.012, +0.014] | +0.004 [-0.008, +0.017] | +0.003 [-0.008, +0.015] | +0.007 |
| all | nn_jaccard | -0.020 ± 0.018 [5-split -0.016] | 0/4 (0/5) | -0.003 [-0.016, +0.012] | -0.046 [-0.063, -0.029] | -0.009 [-0.024, +0.006] | -0.008 [-0.022, +0.006] | -0.016 [-0.032, -0.000] | -0.009 |
| common | top1 | 0.002 ± 0.017 [5-split 0.006] | 2/4 (3/5) | +0.021 [-0.004, +0.046] | -0.011 [-0.034, +0.007] | +0.025 [+0.007, +0.046] | -0.011 [-0.041, +0.015] | +0.007 [-0.007, +0.020] | +0.007 |
| common | top5 | 0.001 ± 0.022 [5-split 0.011] | 2/4 (3/5) | +0.053 [+0.018, +0.092] | -0.007 [-0.037, +0.022] | +0.004 [-0.032, +0.039] | -0.022 [-0.056, +0.015] | +0.029 [+0.003, +0.059] | -0.010 |
| common | rank_pct | 0.004 ± 0.015 [5-split 0.008] | 1/4 (1/5) | +0.026 [-0.002, +0.053] | +0.009 [-0.019, +0.035] | +0.020 [-0.007, +0.046] | -0.015 [-0.045, +0.013] | +0.000 [-0.025, +0.025] | +0.003 |
| common | nn_jaccard | -0.040 ± 0.034 [5-split -0.030] | 0/4 (1/5) | +0.009 [-0.023, +0.041] | -0.088 [-0.127, -0.049] | -0.012 [-0.044, +0.019] | -0.019 [-0.053, +0.019] | -0.042 [-0.078, -0.011] | +0.006 |
| systematic | top1 | -0.003 ± 0.003 [5-split -0.002] | 1/4 (2/5) | +0.003 [-0.010, +0.015] | -0.003 [-0.015, +0.010] | -0.007 [-0.020, +0.006] | -0.003 [-0.012, +0.007] | +0.001 [-0.009, +0.012] | -0.006 |
| systematic | top5 | -0.009 ± 0.006 [5-split -0.011] | 0/4 (0/5) | -0.018 [-0.038, +0.003] | -0.011 [-0.032, +0.008] | -0.001 [-0.022, +0.020] | -0.015 [-0.033, +0.003] | -0.010 [-0.032, +0.012] | -0.017 |
| systematic | rank_pct | 0.005 ± 0.007 [5-split 0.011] | 1/4 (1/5) | +0.035 [+0.021, +0.049] | +0.009 [-0.005, +0.022] | -0.005 [-0.019, +0.009] | +0.011 [-0.003, +0.025] | +0.005 [-0.008, +0.018] | +0.008 |
| systematic | nn_jaccard | -0.012 ± 0.012 [5-split -0.011] | 0/4 (0/5) | -0.008 [-0.022, +0.007] | -0.030 [-0.046, -0.014] | -0.008 [-0.024, +0.008] | -0.004 [-0.017, +0.011] | -0.005 [-0.021, +0.013] | -0.015 |

### iso: inst_A_mean minus letters_name

| subset | metric | mean ± sd [5-split] | splits better (s1..s4, all 5) | s0 | s1 | s2 | s3 | s4 | struct s1..s4 mean |
|---|---|---|---|---|---|---|---|---|---|
| all | top1 | 0.000 ± 0.007 [5-split 0.001] | 2/4 (3/5) | +0.005 [-0.005, +0.016] | -0.008 [-0.019, +0.002] | +0.007 [-0.006, +0.019] | -0.003 [-0.013, +0.008] | +0.004 [-0.005, +0.013] | -0.001 |
| all | top5 | -0.006 ± 0.009 [5-split -0.005] | 1/4 (1/5) | -0.003 [-0.020, +0.016] | -0.009 [-0.025, +0.008] | +0.007 [-0.011, +0.026] | -0.015 [-0.031, +0.002] | -0.005 [-0.022, +0.012] | -0.014 |
| all | rank_pct | 0.005 ± 0.003 [5-split 0.011] | 0/4 (0/5) | +0.033 [+0.020, +0.045] | +0.009 [-0.003, +0.021] | +0.001 [-0.013, +0.013] | +0.005 [-0.007, +0.018] | +0.005 [-0.006, +0.016] | +0.007 |
| all | nn_jaccard | -0.021 ± 0.020 [5-split -0.018] | 0/4 (0/5) | -0.005 [-0.018, +0.010] | -0.049 [-0.066, -0.033] | -0.004 [-0.020, +0.011] | -0.010 [-0.024, +0.003] | -0.022 [-0.038, -0.006] | -0.007 |
| common | top1 | 0.007 ± 0.018 [5-split 0.010] | 2/4 (3/5) | +0.021 [+0.000, +0.046] | -0.007 [-0.030, +0.015] | +0.032 [+0.011, +0.053] | -0.004 [-0.034, +0.022] | +0.007 [-0.007, +0.020] | +0.009 |
| common | top5 | 0.007 ± 0.008 [5-split 0.015] | 2/4 (3/5) | +0.046 [+0.007, +0.089] | +0.000 [-0.030, +0.030] | +0.011 [-0.025, +0.050] | +0.000 [-0.037, +0.037] | +0.016 [-0.013, +0.046] | -0.008 |
| common | rank_pct | 0.002 ± 0.016 [5-split 0.006] | 2/4 (2/5) | +0.024 [-0.003, +0.050] | +0.007 [-0.021, +0.033] | +0.019 [-0.007, +0.046] | -0.020 [-0.050, +0.007] | -0.000 [-0.026, +0.024] | +0.006 |
| common | nn_jaccard | -0.038 ± 0.038 [5-split -0.029] | 1/4 (2/5) | +0.004 [-0.027, +0.035] | -0.082 [-0.123, -0.040] | +0.005 [-0.027, +0.038] | -0.020 [-0.059, +0.019] | -0.053 [-0.089, -0.022] | +0.007 |
| systematic | top1 | -0.003 ± 0.005 [5-split -0.002] | 1/4 (1/5) | -0.001 [-0.013, +0.010] | -0.008 [-0.021, +0.004] | -0.003 [-0.017, +0.010] | -0.003 [-0.012, +0.007] | +0.003 [-0.009, +0.015] | -0.004 |
| systematic | top5 | -0.011 ± 0.011 [5-split -0.013] | 1/4 (1/5) | -0.023 [-0.042, -0.001] | -0.012 [-0.032, +0.007] | +0.006 [-0.017, +0.027] | -0.021 [-0.039, -0.003] | -0.015 [-0.036, +0.007] | -0.016 |
| systematic | rank_pct | 0.006 ± 0.009 [5-split 0.012] | 1/4 (1/5) | +0.036 [+0.021, +0.050] | +0.010 [-0.005, +0.023] | -0.006 [-0.020, +0.007] | +0.014 [+0.000, +0.028] | +0.008 [-0.005, +0.020] | +0.008 |
| systematic | nn_jaccard | -0.015 ± 0.014 [5-split -0.013] | 0/4 (0/5) | -0.008 [-0.023, +0.006] | -0.036 [-0.051, -0.020] | -0.008 [-0.026, +0.009] | -0.007 [-0.019, +0.008] | -0.008 [-0.023, +0.009] | -0.012 |

## 3. Added value (ridge_concat)

Combination minus base alone on the same molecules and split (`@named` = base alone on the named molecules). Struct column: same contrast from s1c (point deltas, mean over struct splits). Top1/top5/nn_jaccard/rank_pct as above; rank_pct negative is better.

### 3a. Absolute scores, pom (ridge_concat)

| feature set | top1 | top5 | rank_pct | nn_jaccard | n_test |
|---|---|---|---|---|---|
| letters_name@named | 0.149 ± 0.006 [5-split 0.151] | 0.366 ± 0.019 [5-split 0.372] | 0.053 ± 0.004 [5-split 0.053] | 0.314 ± 0.022 [5-split 0.310] | 993 |
| letters_name+base_A_mean | 0.192 ± 0.001 [5-split 0.193] | 0.428 ± 0.019 [5-split 0.428] | 0.041 ± 0.003 [5-split 0.042] | 0.357 ± 0.016 [5-split 0.351] | 993 |
| letters_name+rand_A_mean | 0.165 ± 0.009 [5-split 0.164] | 0.383 ± 0.010 [5-split 0.384] | 0.054 ± 0.004 [5-split 0.054] | 0.325 ± 0.022 [5-split 0.320] | 993 |
| chem_fp@named | 0.540 ± 0.035 [5-split 0.540] | 0.827 ± 0.027 [5-split 0.826] | 0.005 ± 0.002 [5-split 0.005] | 0.661 ± 0.022 [5-split 0.656] | 993 |
| chem_fp+base_A_mean | 0.526 ± 0.030 [5-split 0.529] | 0.821 ± 0.030 [5-split 0.824] | 0.005 ± 0.002 [5-split 0.005] | 0.651 ± 0.017 [5-split 0.648] | 993 |

### 3b. pom: paired deltas

| contrast | metric | mean ± sd [5-split] | splits better (s1..s4, all 5) | s0 | s1 | s2 | s3 | s4 | struct s1..s4 mean |
|---|---|---|---|---|---|---|---|---|---|
| letters + trained Qwen vs letters | top1 | 0.043 ± 0.006 [5-split 0.042] | 4/4 (5/5) | +0.037 [+0.020, +0.057] | +0.037 [+0.018, +0.057] | +0.050 [+0.032, +0.072] | +0.043 [+0.025, +0.060] | +0.040 [+0.021, +0.058] | +0.051 |
| letters + trained Qwen vs letters | top5 | 0.062 ± 0.007 [5-split 0.056] | 4/4 (5/5) | +0.032 [+0.010, +0.052] | +0.060 [+0.038, +0.082] | +0.058 [+0.036, +0.082] | +0.057 [+0.038, +0.076] | +0.073 [+0.050, +0.095] | +0.070 |
| letters + trained Qwen vs letters | rank_pct | -0.012 ± 0.002 [5-split -0.012] | 4/4 (5/5) | -0.010 [-0.014, -0.007] | -0.010 [-0.014, -0.006] | -0.010 [-0.014, -0.006] | -0.015 [-0.018, -0.011] | -0.013 [-0.017, -0.010] | -0.007 |
| letters + trained Qwen vs letters | nn_jaccard | 0.043 ± 0.008 [5-split 0.041] | 4/4 (5/5) | +0.037 [+0.021, +0.056] | +0.039 [+0.024, +0.056] | +0.054 [+0.036, +0.075] | +0.041 [+0.024, +0.057] | +0.037 [+0.020, +0.054] | +0.045 |
| letters + random Qwen vs letters | top1 | 0.016 ± 0.005 [5-split 0.013] | 4/4 (5/5) | +0.002 [-0.012, +0.018] | +0.019 [+0.003, +0.037] | +0.010 [-0.004, +0.026] | +0.021 [+0.007, +0.036] | +0.014 [-0.002, +0.030] | +0.016 |
| letters + random Qwen vs letters | top5 | 0.018 ± 0.009 [5-split 0.012] | 4/4 (4/5) | -0.011 [-0.028, +0.007] | +0.023 [+0.002, +0.044] | +0.005 [-0.013, +0.023] | +0.023 [+0.005, +0.040] | +0.020 [+0.001, +0.041] | +0.036 |
| letters + random Qwen vs letters | rank_pct | 0.001 ± 0.003 [5-split 0.001] | 2/4 (2/5) | +0.001 [-0.002, +0.005] | +0.004 [-0.000, +0.009] | -0.000 [-0.004, +0.003] | +0.001 [-0.003, +0.005] | -0.002 [-0.005, +0.001] | -0.002 |
| letters + random Qwen vs letters | nn_jaccard | 0.011 ± 0.006 [5-split 0.010] | 4/4 (5/5) | +0.007 [-0.006, +0.023] | +0.017 [+0.001, +0.034] | +0.009 [-0.005, +0.024] | +0.014 [-0.001, +0.028] | +0.004 [-0.011, +0.019] | +0.013 |
| chem_fp + trained Qwen vs chem_fp | top1 | -0.014 ± 0.011 [5-split -0.011] | 0/4 (0/5) | -0.001 [-0.024, +0.022] | -0.004 [-0.025, +0.018] | -0.017 [-0.040, +0.009] | -0.006 [-0.028, +0.016] | -0.027 [-0.050, -0.005] | +0.014 |
| chem_fp + trained Qwen vs chem_fp | top5 | -0.006 ± 0.007 [5-split -0.003] | 1/4 (2/5) | +0.011 [-0.004, +0.027] | -0.012 [-0.029, +0.006] | -0.002 [-0.019, +0.014] | +0.002 [-0.016, +0.020] | -0.012 [-0.028, +0.003] | +0.006 |
| chem_fp + trained Qwen vs chem_fp | rank_pct | 0.000 ± 0.000 [5-split 0.000] | 1/4 (1/5) | +0.001 [+0.000, +0.001] | +0.001 [-0.000, +0.003] | +0.001 [+0.000, +0.002] | +0.000 [-0.000, +0.001] | -0.000 [-0.000, +0.000] | -0.000 |
| chem_fp + trained Qwen vs chem_fp | nn_jaccard | -0.010 ± 0.005 [5-split -0.008] | 0/4 (0/5) | -0.000 [-0.020, +0.019] | -0.005 [-0.024, +0.014] | -0.016 [-0.036, +0.007] | -0.007 [-0.026, +0.012] | -0.014 [-0.034, +0.006] | +0.013 |
| trained minus random (letters + base_A_mean vs letters + rand_A_mean) | top1 | 0.027 ± 0.010 [5-split 0.028] | 4/4 (5/5) | +0.035 [+0.018, +0.053] | +0.018 [-0.001, +0.036] | +0.040 [+0.022, +0.061] | +0.022 [+0.005, +0.038] | +0.026 [+0.007, +0.045] | +0.034 |
| trained minus random (letters + base_A_mean vs letters + rand_A_mean) | top5 | 0.044 ± 0.010 [5-split 0.044] | 4/4 (5/5) | +0.043 [+0.021, +0.064] | +0.037 [+0.015, +0.059] | +0.053 [+0.031, +0.079] | +0.034 [+0.014, +0.054] | +0.052 [+0.032, +0.073] | +0.034 |
| trained minus random (letters + base_A_mean vs letters + rand_A_mean) | rank_pct | -0.013 ± 0.003 [5-split -0.012] | 4/4 (5/5) | -0.012 [-0.016, -0.008] | -0.015 [-0.020, -0.009] | -0.010 [-0.014, -0.005] | -0.015 [-0.020, -0.011] | -0.011 [-0.016, -0.008] | -0.005 |
| trained minus random (letters + base_A_mean vs letters + rand_A_mean) | nn_jaccard | 0.032 ± 0.010 [5-split 0.031] | 4/4 (5/5) | +0.030 [+0.013, +0.048] | +0.021 [+0.005, +0.038] | +0.045 [+0.027, +0.063] | +0.027 [+0.012, +0.044] | +0.033 [+0.015, +0.050] | +0.032 |

### 3a. Absolute scores, iso (ridge_concat)

| feature set | top1 | top5 | rank_pct | nn_jaccard | n_test |
|---|---|---|---|---|---|
| letters_name@named | 0.018 ± 0.006 [5-split 0.018] | 0.068 ± 0.004 [5-split 0.068] | 0.182 ± 0.009 [5-split 0.179] | 0.203 ± 0.018 [5-split 0.199] | 993 |
| letters_name+base_A_mean | 0.021 ± 0.003 [5-split 0.021] | 0.081 ± 0.011 [5-split 0.079] | 0.173 ± 0.008 [5-split 0.172] | 0.215 ± 0.017 [5-split 0.210] | 993 |
| letters_name+rand_A_mean | 0.019 ± 0.003 [5-split 0.019] | 0.071 ± 0.005 [5-split 0.072] | 0.185 ± 0.007 [5-split 0.182] | 0.203 ± 0.013 [5-split 0.199] | 993 |
| chem_fp@named | 0.032 ± 0.006 [5-split 0.032] | 0.120 ± 0.007 [5-split 0.115] | 0.125 ± 0.005 [5-split 0.126] | 0.246 ± 0.007 [5-split 0.240] | 993 |
| chem_fp+base_A_mean | 0.031 ± 0.007 [5-split 0.031] | 0.125 ± 0.015 [5-split 0.122] | 0.128 ± 0.005 [5-split 0.130] | 0.251 ± 0.014 [5-split 0.246] | 993 |

### 3b. iso: paired deltas

| contrast | metric | mean ± sd [5-split] | splits better (s1..s4, all 5) | s0 | s1 | s2 | s3 | s4 | struct s1..s4 mean |
|---|---|---|---|---|---|---|---|---|---|
| letters + trained Qwen vs letters | top1 | 0.003 ± 0.007 [5-split 0.002] | 2/4 (3/5) | +0.001 [-0.007, +0.008] | -0.003 [-0.011, +0.004] | +0.013 [+0.006, +0.021] | -0.001 [-0.009, +0.007] | +0.002 [-0.004, +0.008] | +0.005 |
| letters + trained Qwen vs letters | top5 | 0.013 ± 0.007 [5-split 0.011] | 4/4 (5/5) | +0.002 [-0.010, +0.014] | +0.016 [+0.004, +0.029] | +0.022 [+0.007, +0.036] | +0.007 [-0.005, +0.020] | +0.007 [-0.006, +0.020] | +0.013 |
| letters + trained Qwen vs letters | rank_pct | -0.009 ± 0.002 [5-split -0.007] | 4/4 (4/5) | +0.001 [-0.005, +0.006] | -0.007 [-0.012, -0.001] | -0.010 [-0.016, -0.004] | -0.011 [-0.016, -0.005] | -0.009 [-0.015, -0.003] | -0.009 |
| letters + trained Qwen vs letters | nn_jaccard | 0.012 ± 0.006 [5-split 0.011] | 4/4 (5/5) | +0.008 [-0.002, +0.017] | +0.006 [-0.004, +0.016] | +0.020 [+0.010, +0.030] | +0.012 [+0.003, +0.023] | +0.010 [+0.002, +0.020] | +0.014 |
| letters + random Qwen vs letters | top1 | 0.001 ± 0.004 [5-split 0.001] | 2/4 (2/5) | -0.001 [-0.007, +0.004] | -0.004 [-0.010, +0.002] | +0.006 [+0.000, +0.012] | +0.000 [-0.009, +0.008] | +0.002 [-0.001, +0.006] | +0.003 |
| letters + random Qwen vs letters | top5 | 0.004 ± 0.008 [5-split 0.003] | 2/4 (3/5) | +0.003 [-0.009, +0.015] | -0.001 [-0.012, +0.010] | -0.006 [-0.019, +0.007] | +0.009 [-0.004, +0.021] | +0.012 [+0.000, +0.025] | +0.011 |
| letters + random Qwen vs letters | rank_pct | 0.003 ± 0.006 [5-split 0.003] | 2/4 (2/5) | +0.003 [-0.002, +0.008] | +0.011 [+0.005, +0.016] | +0.003 [-0.002, +0.008] | -0.002 [-0.007, +0.004] | -0.001 [-0.006, +0.005] | +0.002 |
| letters + random Qwen vs letters | nn_jaccard | 0.000 ± 0.012 [5-split 0.000] | 3/4 (3/5) | -0.000 [-0.009, +0.009] | -0.017 [-0.026, -0.008] | +0.001 [-0.007, +0.010] | +0.010 [-0.001, +0.020] | +0.006 [-0.003, +0.015] | +0.005 |
| chem_fp + trained Qwen vs chem_fp | top1 | -0.001 ± 0.005 [5-split -0.001] | 3/4 (3/5) | -0.001 [-0.010, +0.009] | +0.002 [-0.008, +0.012] | +0.001 [-0.012, +0.013] | -0.008 [-0.020, +0.004] | +0.001 [-0.010, +0.012] | +0.002 |
| chem_fp + trained Qwen vs chem_fp | top5 | 0.005 ± 0.009 [5-split 0.006] | 2/4 (3/5) | +0.011 [-0.005, +0.027] | -0.002 [-0.019, +0.016] | +0.018 [+0.001, +0.035] | +0.005 [-0.012, +0.022] | -0.001 [-0.016, +0.014] | +0.007 |
| chem_fp + trained Qwen vs chem_fp | rank_pct | 0.003 ± 0.002 [5-split 0.003] | 0/4 (0/5) | +0.005 [+0.000, +0.010] | +0.002 [-0.004, +0.006] | +0.001 [-0.004, +0.005] | +0.005 [-0.000, +0.010] | +0.005 [-0.000, +0.009] | -0.002 |
| chem_fp + trained Qwen vs chem_fp | nn_jaccard | 0.005 ± 0.013 [5-split 0.006] | 3/4 (4/5) | +0.006 [-0.005, +0.019] | +0.017 [+0.005, +0.030] | +0.008 [-0.005, +0.020] | -0.013 [-0.026, -0.000] | +0.010 [-0.002, +0.022] | +0.002 |
| trained minus random (letters + base_A_mean vs letters + rand_A_mean) | top1 | 0.002 ± 0.004 [5-split 0.002] | 2/4 (3/5) | +0.002 [-0.005, +0.009] | +0.001 [-0.007, +0.008] | +0.007 [-0.001, +0.017] | -0.001 [-0.010, +0.008] | +0.000 [-0.006, +0.006] | +0.002 |
| trained minus random (letters + base_A_mean vs letters + rand_A_mean) | top5 | 0.010 ± 0.016 [5-split 0.007] | 2/4 (2/5) | -0.001 [-0.013, +0.011] | +0.017 [+0.005, +0.029] | +0.028 [+0.013, +0.043] | -0.002 [-0.014, +0.012] | -0.005 [-0.020, +0.010] | +0.002 |
| trained minus random (letters + base_A_mean vs letters + rand_A_mean) | rank_pct | -0.012 ± 0.004 [5-split -0.010] | 4/4 (5/5) | -0.002 [-0.009, +0.004] | -0.018 [-0.024, -0.012] | -0.013 [-0.019, -0.007] | -0.009 [-0.015, -0.002] | -0.008 [-0.014, -0.002] | -0.011 |
| trained minus random (letters + base_A_mean vs letters + rand_A_mean) | nn_jaccard | 0.012 ± 0.010 [5-split 0.011] | 4/4 (5/5) | +0.008 [-0.001, +0.017] | +0.023 [+0.013, +0.033] | +0.018 [+0.008, +0.029] | +0.002 [-0.009, +0.014] | +0.004 [-0.007, +0.013] | +0.008 |

## 4. Notes

- Test molecules per feature set in namefam_s0 (named molecules only; feature sets missing a few molecules have slightly smaller test sets): rand_A 993, rand_A_mean 993, base_A 993, base_A_mean 993, inst_A 993, inst_A_mean 993, letters_name 993, letters_iupac 982, minilm_name 993, base_IUPAC 982, chem_fp 993, base_ID 982.
- The shuffled controls (letters_name, base_A_mean) permute the train rows of the target (seed 0), as in s1b; they are stored with method `wproc_shuffled`.