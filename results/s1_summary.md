# Stage 1 summary

Means ± sd over the 5 struct splits (struct_s0..s4) unless noted. Best layer chosen on struct_s0 only (by Procrustes top1, k=256 for pom / k=32 for iso, per target). Retrieval is among all held-out molecules of the split (about 1000), so chance1 = 1/n_test ≈ 0.001.

## Headline: target `pom`, Procrustes, k=256

| row | best layer (rel depth) | top1 | top5 | dim_r | chance1 |
|---|---|---|---|---|---|
| shuffled control (base_A, layers 0,4,..,28 pooled) | - | 0.001 ± 0.000 | 0.005 ± 0.001 | -0.006 ± 0.009 | 0.0010 |
| rand_A (best layer) | 1 (0.04) | 0.117 ± 0.005 | 0.297 ± 0.009 | 0.261 ± 0.001 | 0.0010 |
| letters_name | - | 0.232 ± 0.014 | 0.534 ± 0.012 | 0.329 ± 0.003 | 0.0010 |
| base_ID (best layer) | 14 (0.50) | 0.005 ± 0.001 | 0.024 ± 0.001 | 0.104 ± 0.008 | 0.0010 |
| minilm_name | - | 0.131 ± 0.010 | 0.333 ± 0.025 | 0.280 ± 0.004 | 0.0010 |
| minilm_A | - | 0.128 ± 0.010 | 0.338 ± 0.012 | 0.281 ± 0.004 | 0.0010 |
| chem_fp | - | 0.367 ± 0.019 | 0.739 ± 0.047 | 0.573 ± 0.006 | 0.0010 |
| base_A (best layer) | 12 (0.43) | 0.055 ± 0.004 | 0.176 ± 0.009 | 0.293 ± 0.008 | 0.0010 |
| inst_A (best layer) | 9 (0.32) | 0.060 ± 0.005 | 0.183 ± 0.007 | 0.275 ± 0.008 | 0.0010 |
| base_B (best layer) | 6 (0.21) | 0.077 ± 0.006 | 0.240 ± 0.012 | 0.311 ± 0.077 | 0.0010 |

## Headline: target `iso`, Procrustes, k=32

| row | best layer (rel depth) | top1 | top5 | dim_r | chance1 |
|---|---|---|---|---|---|
| shuffled control (base_A, layers 0,4,..,28 pooled) | - | 0.000 ± 0.000 | 0.004 ± 0.001 | -0.002 ± 0.004 | 0.0010 |
| rand_A (best layer) | 1 (0.04) | 0.008 ± 0.002 | 0.035 ± 0.003 | 0.129 ± 0.007 | 0.0010 |
| letters_name | - | 0.014 ± 0.002 | 0.058 ± 0.006 | 0.188 ± 0.011 | 0.0010 |
| base_ID (best layer) | 13 (0.46) | 0.003 ± 0.001 | 0.010 ± 0.003 | 0.053 ± 0.005 | 0.0010 |
| minilm_name | - | 0.010 ± 0.003 | 0.040 ± 0.002 | 0.143 ± 0.008 | 0.0010 |
| minilm_A | - | 0.009 ± 0.002 | 0.039 ± 0.003 | 0.147 ± 0.007 | 0.0010 |
| chem_fp | - | 0.022 ± 0.004 | 0.094 ± 0.007 | 0.244 ± 0.007 | 0.0010 |
| base_A (best layer) | 10 (0.36) | 0.008 ± 0.003 | 0.038 ± 0.003 | 0.120 ± 0.006 | 0.0010 |
| inst_A (best layer) | 8 (0.29) | 0.010 ± 0.002 | 0.039 ± 0.003 | 0.121 ± 0.007 | 0.0010 |
| base_B (best layer) | 9 (0.32) | 0.012 ± 0.003 | 0.059 ± 0.002 | 0.163 ± 0.032 | 0.0010 |

Other LLM runs, best layer on struct_s0 (pom / iso top1, struct mean):

| run | pom best layer | pom top1 | iso best layer | iso top1 |
|---|---|---|---|---|
| base_A | 12 (0.43) | 0.055 ± 0.004 | 10 (0.36) | 0.008 ± 0.003 |
| base_B | 6 (0.21) | 0.077 ± 0.006 | 9 (0.32) | 0.012 ± 0.003 |
| base_ID | 14 (0.50) | 0.005 ± 0.001 | 13 (0.46) | 0.003 ± 0.001 |
| base_IUPAC | 2 (0.07) | 0.090 ± 0.007 | 8 (0.29) | 0.012 ± 0.003 |
| inst_A | 9 (0.32) | 0.060 ± 0.005 | 8 (0.29) | 0.010 ± 0.002 |
| inst_IUPAC | 2 (0.07) | 0.087 ± 0.007 | 8 (0.29) | 0.011 ± 0.002 |
| rand_A | 1 (0.04) | 0.117 ± 0.005 | 1 (0.04) | 0.008 ± 0.002 |

## Ridge vs Procrustes, base_A at best layer

| target | k | method | top1 | top5 | dim_r |
|---|---|---|---|---|---|
| pom (L12) | 64 | procrustes | 0.040 ± 0.005 | 0.139 ± 0.011 | 0.291 ± 0.009 |
| pom (L12) | 64 | ridge | 0.066 ± 0.005 | 0.209 ± 0.014 | 0.503 ± 0.005 |
| pom (L12) | 256 | procrustes | 0.055 ± 0.004 | 0.176 ± 0.009 | 0.293 ± 0.008 |
| pom (L12) | 256 | ridge | 0.143 ± 0.007 | 0.366 ± 0.015 | 0.583 ± 0.006 |
| pom (L12) | 512 | procrustes | 0.058 ± 0.002 | 0.179 ± 0.007 | 0.298 ± 0.008 |
| pom (L12) | 512 | ridge | 0.177 ± 0.008 | 0.424 ± 0.018 | 0.608 ± 0.006 |
| iso (L10) | 32 | procrustes | 0.008 ± 0.003 | 0.038 ± 0.003 | 0.120 ± 0.006 |
| iso (L10) | 32 | ridge | 0.009 ± 0.003 | 0.044 ± 0.004 | 0.188 ± 0.004 |
| iso (L10) | 256 | procrustes | 0.011 ± 0.003 | 0.045 ± 0.004 | 0.143 ± 0.008 |
| iso (L10) | 256 | ridge | 0.023 ± 0.003 | 0.086 ± 0.005 | 0.275 ± 0.006 |

## Common vs systematic names (pom, k=256, Procrustes, struct splits)

top1 among test molecules of each name_type (rank still among all test molecules).

| feature set | layer | top1 all | top1 common | top1 systematic |
|---|---|---|---|---|
| base_A | 12 (0.43) | 0.055 ± 0.004 | 0.048 ± 0.015 | 0.058 ± 0.008 |
| base_B | 6 (0.21) | 0.077 ± 0.006 | 0.077 ± 0.009 | 0.077 ± 0.009 |
| inst_A | 9 (0.32) | 0.060 ± 0.005 | 0.053 ± 0.012 | 0.063 ± 0.007 |
| rand_A | 1 (0.04) | 0.117 ± 0.005 | 0.064 ± 0.014 | 0.136 ± 0.006 |
| letters_name | - | 0.232 ± 0.014 | 0.167 ± 0.009 | 0.254 ± 0.020 |
| minilm_name | - | 0.131 ± 0.010 | 0.095 ± 0.021 | 0.143 ± 0.013 |
| chem_fp | - | 0.367 ± 0.019 | 0.344 ± 0.022 | 0.375 ± 0.024 |

## Name vs IUPAC on molecules having both (struct splits, Procrustes; both-subset rows re-ranked within that subset)

| feature set (both-subset) | layer | pom top1 | pom top5 | iso top1 | iso top5 |
|---|---|---|---|---|---|
| base_A | 12 (0.43) | 0.055 ± 0.002 | 0.177 ± 0.008 | 0.007 ± 0.003 | 0.039 ± 0.005 |
| base_IUPAC | 2 (0.07) | 0.090 ± 0.007 | 0.269 ± 0.010 | 0.009 ± 0.004 | 0.042 ± 0.004 |
| letters_name | - | 0.234 ± 0.016 | 0.534 ± 0.010 | 0.013 ± 0.004 | 0.059 ± 0.007 |
| letters_iupac | - | 0.338 ± 0.008 | 0.677 ± 0.027 | 0.017 ± 0.003 | 0.071 ± 0.007 |

Full-subset versions (own molecule subsets, own best layer):

| feature set | layer | pom top1 | iso top1 |
|---|---|---|---|
| base_A | 12 (0.43) | 0.055 ± 0.004 | 0.008 ± 0.003 |
| base_IUPAC | 2 (0.07) | 0.090 ± 0.007 | 0.012 ± 0.003 |
| inst_A | 9 (0.32) | 0.060 ± 0.005 | 0.010 ± 0.002 |
| inst_IUPAC | 2 (0.07) | 0.087 ± 0.007 | 0.011 ± 0.002 |
| letters_name | - | 0.232 ± 0.014 | 0.014 ± 0.002 |
| letters_iupac | - | 0.338 ± 0.008 | 0.018 ± 0.004 |

## Split comparison, base_A at its struct_s0-best layer (pom k=256; iso k=32)

| split | pom top1 | pom top5 | pom dim_r | iso top1 | iso top5 | letters_name pom top1 |
|---|---|---|---|---|---|---|
| struct (mean of 5) | 0.055 ± 0.004 | 0.176 ± 0.009 | 0.293 ± 0.008 | 0.008 ± 0.003 | 0.038 ± 0.003 | 0.232 ± 0.014 |
| cluster_s0 (Butina) | 0.051 ± 0.000 | 0.185 ± 0.000 | 0.309 ± 0.000 | 0.007 ± 0.000 | 0.031 ± 0.000 | 0.216 ± 0.000 |
| murcko_s0 | 0.063 ± 0.000 | 0.198 ± 0.000 | 0.318 ± 0.000 | 0.011 ± 0.000 | 0.055 ± 0.000 | 0.206 ± 0.000 |
| random_s0 | 0.055 ± 0.000 | 0.204 ± 0.000 | 0.302 ± 0.000 | 0.008 ± 0.000 | 0.040 ± 0.000 | 0.281 ± 0.000 |

(cluster/murcko/random: single split, so no sd. Best layer was chosen on struct_s0, which is a different split from these.)

## Label probe (ridge on PCA-256 -> binary labels), struct splits

Rough context only: Text2Smell's Leffingwell table reports MoLFormer 0.84 and Claude Sonnet 4.5 0.79 AUROC (generated ratings, a different protocol, so the comparison is rough).

| row | layer | auroc138 | #labels (mean) | auroc_lf113 | #labels (mean) |
|---|---|---|---|---|---|
| shuffled control (base_A, layers 0,4,..,28 pooled) | - | 0.5 by construction (no shuffled probe run) | | | |
| rand_A (best layer) | 1 (0.04) | 0.759 ± 0.009 | 134 | 0.786 ± 0.010 | 94 |
| letters_name | - | 0.808 ± 0.008 | 134 | 0.832 ± 0.011 | 94 |
| base_ID (best layer) | 14 (0.50) | 0.589 ± 0.008 | 134 | 0.578 ± 0.008 | 93 |
| minilm_name | - | 0.771 ± 0.008 | 134 | 0.799 ± 0.005 | 94 |
| minilm_A | - | 0.775 ± 0.009 | 134 | 0.799 ± 0.006 | 94 |
| chem_fp | - | 0.844 ± 0.003 | 134 | 0.867 ± 0.007 | 94 |
| base_A (best layer) | 12 (0.43) | 0.789 ± 0.011 | 134 | 0.815 ± 0.009 | 94 |
| inst_A (best layer) | 9 (0.32) | 0.783 ± 0.008 | 134 | 0.814 ± 0.005 | 94 |
| base_B (best layer) | 6 (0.21) | 0.783 ± 0.012 | 134 | 0.811 ± 0.007 | 94 |

Best-AUROC layer for base_A (struct mean over splits, pick by mean over the 5 splits: NOT the s0-only rule, shown for information):

- base_A auroc138 best layer 28: 0.792

## k sweep, base_A at best layer (struct splits)

| target | k | method | top1 | top5 | dim_r |
|---|---|---|---|---|---|
| pom (L12) | 64 | procrustes | 0.040 ± 0.005 | 0.139 ± 0.011 | 0.291 ± 0.009 |
| pom (L12) | 64 | ridge | 0.066 ± 0.005 | 0.209 ± 0.014 | 0.503 ± 0.005 |
| pom (L12) | 256 | procrustes | 0.055 ± 0.004 | 0.176 ± 0.009 | 0.293 ± 0.008 |
| pom (L12) | 256 | ridge | 0.143 ± 0.007 | 0.366 ± 0.015 | 0.583 ± 0.006 |
| pom (L12) | 512 | procrustes | 0.058 ± 0.002 | 0.179 ± 0.007 | 0.298 ± 0.008 |
| pom (L12) | 512 | ridge | 0.177 ± 0.008 | 0.424 ± 0.018 | 0.608 ± 0.006 |
| iso (L10) | 32 | procrustes | 0.008 ± 0.003 | 0.038 ± 0.003 | 0.120 ± 0.006 |
| iso (L10) | 32 | ridge | 0.009 ± 0.003 | 0.044 ± 0.004 | 0.188 ± 0.004 |
| iso (L10) | 256 | procrustes | 0.011 ± 0.003 | 0.045 ± 0.004 | 0.143 ± 0.008 |
| iso (L10) | 256 | ridge | 0.023 ± 0.003 | 0.086 ± 0.005 | 0.275 ± 0.006 |

## pom_exp2 robustness (struct_s0 only; same layer as the exp1 choice)

| feature set | layer | target | k | Procrustes top1 | top5 | dim_r |
|---|---|---|---|---|---|---|
| base_A | 12 (0.43) | pom | 64 | 0.043 | 0.136 | 0.292 |
| base_A | 12 (0.43) | pom | 256 | 0.059 | 0.165 | 0.292 |
| base_A | 12 (0.43) | pom | 512 | 0.059 | 0.169 | 0.298 |
| base_A | 12 (0.43) | pom_exp2 | 64 | 0.041 | 0.129 | 0.291 |
| base_A | 12 (0.43) | pom_exp2 | 256 | 0.057 | 0.164 | 0.292 |
| base_A | 12 (0.43) | pom_exp2 | 512 | 0.059 | 0.167 | 0.297 |
| letters_name | - | pom | 64 | 0.137 | 0.352 | 0.359 |
| letters_name | - | pom | 256 | 0.250 | 0.535 | 0.324 |
| letters_name | - | pom | 512 | 0.273 | 0.571 | 0.352 |
| letters_name | - | pom_exp2 | 64 | 0.124 | 0.340 | 0.361 |
| letters_name | - | pom_exp2 | 256 | 0.246 | 0.517 | 0.326 |
| letters_name | - | pom_exp2 | 512 | 0.263 | 0.553 | 0.353 |
| chem_fp | - | pom | 64 | 0.301 | 0.671 | 0.569 |
| chem_fp | - | pom | 256 | 0.380 | 0.758 | 0.572 |
| chem_fp | - | pom | 512 | 0.382 | 0.766 | 0.578 |
| chem_fp | - | pom_exp2 | 64 | 0.297 | 0.667 | 0.568 |
| chem_fp | - | pom_exp2 | 256 | 0.379 | 0.763 | 0.571 |
| chem_fp | - | pom_exp2 | 512 | 0.389 | 0.767 | 0.577 |
| minilm_name | - | pom | 64 | 0.102 | 0.258 | 0.297 |
| minilm_name | - | pom | 256 | 0.138 | 0.335 | 0.283 |
| minilm_name | - | pom | 512 | 0.138 | 0.340 | 0.288 |
| minilm_name | - | pom_exp2 | 64 | 0.081 | 0.247 | 0.301 |
| minilm_name | - | pom_exp2 | 256 | 0.136 | 0.351 | 0.286 |
| minilm_name | - | pom_exp2 | 512 | 0.137 | 0.352 | 0.291 |

Best base_A layer on exp2 alone: 12 (top1 0.057) vs exp1-chosen layer 12 (exp2 top1 0.057).

## CCA shared dimensions (sum of squared canonical correlations; X = PCA-50 of features, Y = PCA-50 of target, reg 1e-3 on standardized PCs; struct splits)

Mascart et al. reference values: fine-tuned MiniLM vs POM about 15, DeepNose vs POM about 21. Those were computed in-sample on all molecules, so the comparable number here is `cca_train`, not `cca_heldout`.

| feature set | layer | target | cca_train | cca_heldout |
|---|---|---|---|---|
| base_A | 12 (0.43) | pom | 7.02 ± 0.05 | 5.74 ± 0.07 |
| base_A | 10 (0.36) | iso | 3.10 ± 0.04 | 2.43 ± 0.09 |
| chem_fp | - | pom | 15.34 ± 0.08 | 14.16 ± 0.14 |
| chem_fp | - | iso | 4.69 ± 0.05 | 3.98 ± 0.16 |
| minilm_name | - | pom | 6.69 ± 0.02 | 5.38 ± 0.10 |
| minilm_name | - | iso | 2.58 ± 0.04 | 1.93 ± 0.11 |
| letters_name | - | pom | 9.65 ± 0.10 | 8.30 ± 0.07 |
| letters_name | - | iso | 3.74 ± 0.08 | 3.01 ± 0.15 |
