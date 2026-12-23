# Stage 2 conclusions

Verdicts require two 95% percentile bootstrap intervals to exclude zero: a split-then-query bootstrap and a molecule-cluster bootstrap that resamples molecules shared across overlapping splits with fitted models held fixed. Intervals are per contrast, not adjusted for the number of contrasts, and conditional on this molecule set. On overlapping split sets (namefam20) cite only the verdict column. Ranks are conditional on each split's candidate set of test molecules.

Stage 2 scaling ladder: Qwen2.5 base models, mean-pooled name-span hidden states, frozen stage 1 retrieval protocol. Models without a per-query file are listed as pending; re-run `src/s2_report.py` once their files exist.

## 0. Primary family

Fixed before results. For each trained ladder model M, target pom, metrics top1 and top5, tables struct v2 (s1..s4) and namefam20: (a) M vs letters_name, common subset; (d) letters_name+M vs letters_name@named, all; (f) letters_name+M vs letters_name+rand(M), all, only where a random control exists; (h) M vs base_A_mean (1.5B fp32), all and common, for M other than base_A_mean. Every other contrast in this file is exploratory. The rule is the stage 1f rule (both CIs exclude 0 on the same side).

The robustness verdict applies the same rule with the struct_s0 test molecules removed from every split (both sides); it is n/a when no struct split file is supplied. Ranks are not recomputed after the removal.

A model is marked exploratory when its precision bridge is NOT EQUIVALENT or pending: q3b_bf16_mean if bridge 1 fails, every 4-bit model (7B, 14B) if bridge 2 or 3 fails (see section 3).

| model | table | contrast | subset | metric | mean | hier CI | cluster CI | verdict | robustness verdict |
|---|---|---|---|---|---|---|---|---|---|
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | common | top1 | +0.0369 | [+0.0093, +0.0646] | [+0.0121, +0.0623] | A better | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | common | top5 | +0.0111 | [-0.0279, +0.0471] | [-0.0198, +0.0390] | no reliable difference | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | d. letters_name+q0p5b_mean vs letters_name@named | all | top1 | +0.0290 | [+0.0145, +0.0439] | [+0.0187, +0.0396] | A better | A better |
| q0p5b_mean | struct v2 (s1..s4) | d. letters_name+q0p5b_mean vs letters_name@named | all | top5 | +0.0471 | [+0.0367, +0.0578] | [+0.0367, +0.0575] | A better | A better |
| q0p5b_mean | struct v2 (s1..s4) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | top1 | +0.0045 | [-0.0073, +0.0164] | [-0.0049, +0.0148] | no reliable difference | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | top5 | +0.0118 | [+0.0015, +0.0233] | [+0.0026, +0.0214] | A better | A better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | all | top1 | -0.0234 | [-0.0410, -0.0058] | [-0.0370, -0.0097] | B better | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | all | top5 | -0.0304 | [-0.0487, -0.0116] | [-0.0451, -0.0160] | B better | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | common | top1 | -0.0333 | [-0.0656, +0.0017] | [-0.0606, -0.0072] | no reliable difference | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | common | top5 | -0.0392 | [-0.0756, -0.0030] | [-0.0682, -0.0106] | B better | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | common | top1 | +0.0295 | [+0.0164, +0.0434] | [+0.0079, +0.0512] | A better | A better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | common | top5 | +0.0329 | [+0.0133, +0.0511] | [-0.0009, +0.0668] | no reliable difference | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | d. letters_name+q0p5b_mean vs letters_name@named | all | top1 | +0.0172 | [+0.0127, +0.0217] | [+0.0108, +0.0235] | A better | A better |
| q0p5b_mean | namefam20 (s0..s19) | d. letters_name+q0p5b_mean vs letters_name@named | all | top5 | +0.0360 | [+0.0297, +0.0422] | [+0.0275, +0.0445] | A better | A better |
| q0p5b_mean | namefam20 (s0..s19) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | top1 | +0.0096 | [+0.0053, +0.0144] | [+0.0034, +0.0156] | A better | A better |
| q0p5b_mean | namefam20 (s0..s19) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | top5 | +0.0175 | [+0.0110, +0.0237] | [+0.0085, +0.0263] | A better | A better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | all | top1 | -0.0119 | [-0.0179, -0.0061] | [-0.0226, -0.0009] | B better | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | all | top5 | -0.0226 | [-0.0324, -0.0128] | [-0.0375, -0.0075] | B better | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | common | top1 | +0.0013 | [-0.0142, +0.0174] | [-0.0239, +0.0254] | no reliable difference | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | common | top5 | -0.0222 | [-0.0415, -0.0026] | [-0.0530, +0.0083] | no reliable difference | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | top1 | +0.0702 | [+0.0414, +0.0981] | [+0.0419, +0.0991] | A better | A better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | top5 | +0.0503 | [+0.0130, +0.0894] | [+0.0195, +0.0806] | A better | A better |
| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | top1 | +0.0508 | [+0.0379, +0.0634] | [+0.0402, +0.0621] | A better | A better |
| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | top5 | +0.0697 | [+0.0553, +0.0836] | [+0.0582, +0.0814] | A better | A better |
| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | top1 | +0.0345 | [+0.0209, +0.0486] | [+0.0227, +0.0459] | A better | A better |
| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | top5 | +0.0340 | [+0.0203, +0.0503] | [+0.0233, +0.0443] | A better | A better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | top1 | +0.0282 | [+0.0137, +0.0421] | [+0.0049, +0.0533] | A better | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | top5 | +0.0551 | [+0.0348, +0.0744] | [+0.0240, +0.0863] | A better | A better |
| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | top1 | +0.0268 | [+0.0220, +0.0318] | [+0.0196, +0.0342] | A better | A better |
| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | top5 | +0.0530 | [+0.0464, +0.0595] | [+0.0433, +0.0634] | A better | A better |
| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | top1 | +0.0175 | [+0.0129, +0.0229] | [+0.0094, +0.0255] | A better | A better |
| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | top5 | +0.0393 | [+0.0332, +0.0459] | [+0.0286, +0.0502] | A better | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | common | top1 | +0.0858 | [+0.0542, +0.1159] | [+0.0577, +0.1149] | A better | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | common | top5 | +0.0773 | [+0.0400, +0.1128] | [+0.0458, +0.1083] | A better | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | top1 | +0.0551 | [+0.0393, +0.0707] | [+0.0428, +0.0677] | A better | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | top5 | +0.0700 | [+0.0573, +0.0821] | [+0.0590, +0.0814] | A better | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | top1 | +0.0335 | [+0.0199, +0.0482] | [+0.0216, +0.0455] | A better | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | top5 | +0.0392 | [+0.0269, +0.0517] | [+0.0288, +0.0501] | A better | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | all | top1 | +0.0187 | [+0.0008, +0.0381] | [+0.0059, +0.0317] | A better | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | all | top5 | +0.0121 | [-0.0028, +0.0263] | [-0.0006, +0.0242] | no reliable difference | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | common | top1 | +0.0157 | [-0.0106, +0.0420] | [-0.0122, +0.0429] | no reliable difference | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | common | top5 | +0.0270 | [-0.0031, +0.0543] | [+0.0009, +0.0543] | no reliable difference | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | common | top1 | +0.0513 | [+0.0368, +0.0657] | [+0.0249, +0.0788] | A better | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | common | top5 | +0.0733 | [+0.0535, +0.0933] | [+0.0390, +0.1089] | A better | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | top1 | +0.0389 | [+0.0336, +0.0448] | [+0.0304, +0.0470] | A better | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | top5 | +0.0702 | [+0.0634, +0.0769] | [+0.0596, +0.0814] | A better | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | top1 | +0.0290 | [+0.0242, +0.0340] | [+0.0201, +0.0380] | A better | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | top5 | +0.0476 | [+0.0407, +0.0546] | [+0.0363, +0.0586] | A better | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | all | top1 | +0.0120 | [+0.0058, +0.0183] | [+0.0018, +0.0222] | A better | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | all | top5 | +0.0244 | [+0.0157, +0.0329] | [+0.0109, +0.0380] | A better | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | common | top1 | +0.0231 | [+0.0097, +0.0359] | [+0.0005, +0.0440] | A better | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | common | top5 | +0.0181 | [+0.0026, +0.0341] | [-0.0094, +0.0463] | no reliable difference | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | common | top1 | +0.0981 | [+0.0659, +0.1300] | [+0.0674, +0.1283] | A better | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | common | top5 | +0.0980 | [+0.0584, +0.1360] | [+0.0627, +0.1311] | A better | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | top1 | +0.0752 | [+0.0601, +0.0906] | [+0.0626, +0.0874] | A better | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | top5 | +0.0946 | [+0.0803, +0.1087] | [+0.0819, +0.1076] | A better | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | all | top1 | +0.0234 | [+0.0073, +0.0407] | [+0.0091, +0.0380] | A better | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | all | top5 | +0.0357 | [+0.0207, +0.0504] | [+0.0215, +0.0503] | A better | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | common | top1 | +0.0279 | [-0.0086, +0.0647] | [-0.0008, +0.0567] | no reliable difference | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | common | top5 | +0.0477 | [+0.0097, +0.0877] | [+0.0185, +0.0763] | A better | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | common | top1 | +0.0502 | [+0.0356, +0.0649] | [+0.0228, +0.0768] | A better | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | common | top5 | +0.0817 | [+0.0635, +0.1008] | [+0.0408, +0.1189] | A better | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | top1 | +0.0490 | [+0.0440, +0.0543] | [+0.0400, +0.0580] | A better | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | top5 | +0.0888 | [+0.0820, +0.0961] | [+0.0776, +0.1015] | A better | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | all | top1 | +0.0215 | [+0.0148, +0.0283] | [+0.0104, +0.0328] | A better | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | all | top5 | +0.0458 | [+0.0370, +0.0546] | [+0.0303, +0.0618] | A better | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | common | top1 | +0.0220 | [+0.0057, +0.0388] | [-0.0052, +0.0489] | no reliable difference | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | common | top5 | +0.0265 | [+0.0094, +0.0445] | [-0.0076, +0.0590] | no reliable difference | no reliable difference |
| q14b_4bit_mean | pending (no per-query file) | | | | | | | | |

f skipped for q7b_4bit_mean: no random control in the registry.

Section 2b and the agreement grid in section 2c show every contrast on all four metrics and both targets.

## 1. Scaling table

Mean ± sd over the table's splits, wproc k=256, each model at its own struct_s0-chosen layers for the target shown (layer, relative depth = layer / num_hidden_layers). Four metrics, one table per target. rank_pct: lower is better. Reference rows: letters_name (spelling) and chem_fp (structure). Random-control rows are the untrained twins of the ladder models. Rows with no per-query file yet are pending.

### struct v2 (s1..s4), all test names, target pom

| model | size | precision | layer (rel) | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 1 (0.04) | 0.262 ± 0.017 | 0.572 ± 0.018 | 0.029 ± 0.003 | 0.405 ± 0.008 |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 0.285 ± 0.010 | 0.602 ± 0.015 | 0.024 ± 0.003 | 0.428 ± 0.013 |
| q3b_bf16_mean | 3B | bf16 | 10 (0.28) | 0.304 ± 0.026 | 0.614 ± 0.019 | 0.021 ± 0.002 | 0.445 ± 0.023 |
| q7b_4bit_mean | 7B | 4-bit | 11 (0.39) | 0.309 ± 0.022 | 0.638 ± 0.017 | 0.018 ± 0.002 | 0.450 ± 0.021 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| q0p5b_rand_mean (random weights) | 0.5B | fp32 | 0 (0.00) | 0.229 ± 0.010 | 0.518 ± 0.019 | 0.037 ± 0.003 | 0.366 ± 0.010 |
| rand_A_mean (random weights) | 1.5B | fp32 | 0 (0.00) | 0.229 ± 0.009 | 0.531 ± 0.023 | 0.035 ± 0.003 | 0.372 ± 0.010 |
| q3b_rand_bf16_mean (random weights) | 3B | bf16 | 0 (0.00) | 0.226 ± 0.007 | 0.520 ± 0.015 | 0.036 ± 0.003 | 0.367 ± 0.006 |
| letters_name | reference | n/a | n/a | 0.284 ± 0.004 | 0.637 ± 0.009 | 0.021 ± 0.001 | 0.430 ± 0.002 |
| chem_fp | reference | n/a | n/a | 0.637 ± 0.026 | 0.922 ± 0.018 | 0.002 ± 0.001 | 0.735 ± 0.016 |

### struct v2 (s1..s4), all test names, target iso

| model | size | precision | layer (rel) | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 21 (0.88) | 0.025 ± 0.005 | 0.107 ± 0.006 | 0.163 ± 0.004 | 0.203 ± 0.008 |
| base_A_mean | 1.5B | fp32 | 8 (0.29) | 0.033 ± 0.006 | 0.123 ± 0.005 | 0.142 ± 0.005 | 0.221 ± 0.013 |
| q3b_bf16_mean | 3B | bf16 | 14 (0.39) | 0.029 ± 0.005 | 0.127 ± 0.006 | 0.140 ± 0.005 | 0.221 ± 0.010 |
| q7b_4bit_mean | 7B | 4-bit | 7 (0.25) | 0.036 ± 0.007 | 0.142 ± 0.008 | 0.129 ± 0.005 | 0.235 ± 0.008 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| q0p5b_rand_mean (random weights) | 0.5B | fp32 | 0 (0.00) | 0.030 ± 0.005 | 0.107 ± 0.007 | 0.175 ± 0.004 | 0.198 ± 0.010 |
| rand_A_mean (random weights) | 1.5B | fp32 | 0 (0.00) | 0.030 ± 0.003 | 0.111 ± 0.005 | 0.171 ± 0.003 | 0.202 ± 0.009 |
| q3b_rand_bf16_mean (random weights) | 3B | bf16 | 0 (0.00) | 0.030 ± 0.005 | 0.111 ± 0.014 | 0.169 ± 0.003 | 0.201 ± 0.011 |
| letters_name | reference | n/a | n/a | 0.036 ± 0.003 | 0.137 ± 0.004 | 0.136 ± 0.002 | 0.230 ± 0.006 |
| chem_fp | reference | n/a | n/a | 0.043 ± 0.005 | 0.168 ± 0.008 | 0.104 ± 0.003 | 0.264 ± 0.011 |

### struct v2 (s1..s4), common test names, target pom

| model | size | precision | layer (rel) | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 1 (0.04) | 0.239 ± 0.024 | 0.507 ± 0.027 | 0.048 ± 0.009 | 0.400 ± 0.023 |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 0.272 ± 0.025 | 0.546 ± 0.030 | 0.042 ± 0.011 | 0.441 ± 0.021 |
| q3b_bf16_mean | 3B | bf16 | 10 (0.28) | 0.288 ± 0.027 | 0.573 ± 0.025 | 0.031 ± 0.006 | 0.466 ± 0.016 |
| q7b_4bit_mean | 7B | 4-bit | 11 (0.39) | 0.300 ± 0.035 | 0.594 ± 0.032 | 0.026 ± 0.004 | 0.478 ± 0.029 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| q0p5b_rand_mean (random weights) | 0.5B | fp32 | 0 (0.00) | 0.220 ± 0.012 | 0.452 ± 0.045 | 0.057 ± 0.005 | 0.372 ± 0.009 |
| rand_A_mean (random weights) | 1.5B | fp32 | 0 (0.00) | 0.200 ± 0.017 | 0.475 ± 0.046 | 0.055 ± 0.005 | 0.360 ± 0.021 |
| q3b_rand_bf16_mean (random weights) | 3B | bf16 | 0 (0.00) | 0.205 ± 0.011 | 0.452 ± 0.029 | 0.058 ± 0.009 | 0.365 ± 0.015 |
| letters_name | reference | n/a | n/a | 0.202 ± 0.024 | 0.496 ± 0.010 | 0.036 ± 0.004 | 0.377 ± 0.021 |
| chem_fp | reference | n/a | n/a | 0.643 ± 0.044 | 0.913 ± 0.023 | 0.002 ± 0.000 | 0.763 ± 0.020 |

### struct v2 (s1..s4), common test names, target iso

| model | size | precision | layer (rel) | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 21 (0.88) | 0.026 ± 0.006 | 0.108 ± 0.023 | 0.170 ± 0.008 | 0.224 ± 0.005 |
| base_A_mean | 1.5B | fp32 | 8 (0.29) | 0.043 ± 0.011 | 0.133 ± 0.013 | 0.141 ± 0.005 | 0.251 ± 0.013 |
| q3b_bf16_mean | 3B | bf16 | 14 (0.39) | 0.039 ± 0.003 | 0.155 ± 0.007 | 0.132 ± 0.009 | 0.267 ± 0.013 |
| q7b_4bit_mean | 7B | 4-bit | 7 (0.25) | 0.042 ± 0.009 | 0.159 ± 0.020 | 0.126 ± 0.005 | 0.275 ± 0.007 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| q0p5b_rand_mean (random weights) | 0.5B | fp32 | 0 (0.00) | 0.030 ± 0.011 | 0.097 ± 0.011 | 0.190 ± 0.009 | 0.207 ± 0.009 |
| rand_A_mean (random weights) | 1.5B | fp32 | 0 (0.00) | 0.030 ± 0.010 | 0.104 ± 0.012 | 0.181 ± 0.012 | 0.213 ± 0.007 |
| q3b_rand_bf16_mean (random weights) | 3B | bf16 | 0 (0.00) | 0.032 ± 0.010 | 0.113 ± 0.013 | 0.182 ± 0.004 | 0.213 ± 0.009 |
| letters_name | reference | n/a | n/a | 0.036 ± 0.005 | 0.143 ± 0.017 | 0.138 ± 0.007 | 0.245 ± 0.018 |
| chem_fp | reference | n/a | n/a | 0.051 ± 0.015 | 0.183 ± 0.017 | 0.096 ± 0.003 | 0.296 ± 0.027 |

### namefam20 (s0..s19), all test names, target pom

| model | size | precision | layer (rel) | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 1 (0.04) | 0.128 ± 0.011 | 0.331 ± 0.020 | 0.057 ± 0.004 | 0.297 ± 0.012 |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 0.140 ± 0.011 | 0.353 ± 0.022 | 0.050 ± 0.004 | 0.318 ± 0.011 |
| q3b_bf16_mean | 3B | bf16 | 10 (0.28) | 0.152 ± 0.010 | 0.377 ± 0.014 | 0.046 ± 0.004 | 0.331 ± 0.009 |
| q7b_4bit_mean | 7B | 4-bit | 11 (0.39) | 0.162 ± 0.012 | 0.399 ± 0.020 | 0.037 ± 0.004 | 0.337 ± 0.011 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| q0p5b_rand_mean (random weights) | 0.5B | fp32 | 0 (0.00) | 0.099 ± 0.009 | 0.258 ± 0.016 | 0.075 ± 0.007 | 0.254 ± 0.011 |
| rand_A_mean (random weights) | 1.5B | fp32 | 0 (0.00) | 0.096 ± 0.009 | 0.267 ± 0.016 | 0.079 ± 0.006 | 0.254 ± 0.008 |
| q3b_rand_bf16_mean (random weights) | 3B | bf16 | 0 (0.00) | 0.094 ± 0.008 | 0.262 ± 0.015 | 0.079 ± 0.007 | 0.256 ± 0.010 |
| letters_name | reference | n/a | n/a | 0.142 ± 0.009 | 0.369 ± 0.020 | 0.036 ± 0.003 | 0.321 ± 0.012 |
| chem_fp | reference | n/a | n/a | 0.463 ± 0.017 | 0.789 ± 0.015 | 0.004 ± 0.000 | 0.609 ± 0.011 |

### namefam20 (s0..s19), all test names, target iso

| model | size | precision | layer (rel) | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 21 (0.88) | 0.013 ± 0.002 | 0.056 ± 0.005 | 0.203 ± 0.004 | 0.177 ± 0.007 |
| base_A_mean | 1.5B | fp32 | 8 (0.29) | 0.017 ± 0.003 | 0.070 ± 0.005 | 0.185 ± 0.006 | 0.201 ± 0.007 |
| q3b_bf16_mean | 3B | bf16 | 14 (0.39) | 0.015 ± 0.004 | 0.069 ± 0.007 | 0.178 ± 0.006 | 0.206 ± 0.007 |
| q7b_4bit_mean | 7B | 4-bit | 7 (0.25) | 0.018 ± 0.003 | 0.072 ± 0.006 | 0.175 ± 0.006 | 0.213 ± 0.007 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| q0p5b_rand_mean (random weights) | 0.5B | fp32 | 0 (0.00) | 0.011 ± 0.003 | 0.052 ± 0.006 | 0.232 ± 0.008 | 0.156 ± 0.006 |
| rand_A_mean (random weights) | 1.5B | fp32 | 0 (0.00) | 0.011 ± 0.003 | 0.055 ± 0.006 | 0.225 ± 0.008 | 0.163 ± 0.006 |
| q3b_rand_bf16_mean (random weights) | 3B | bf16 | 0 (0.00) | 0.011 ± 0.003 | 0.054 ± 0.005 | 0.224 ± 0.008 | 0.160 ± 0.007 |
| letters_name | reference | n/a | n/a | 0.016 ± 0.003 | 0.065 ± 0.005 | 0.172 ± 0.006 | 0.213 ± 0.008 |
| chem_fp | reference | n/a | n/a | 0.029 ± 0.004 | 0.109 ± 0.008 | 0.136 ± 0.005 | 0.238 ± 0.010 |

### namefam20 (s0..s19), common test names, target pom

| model | size | precision | layer (rel) | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 1 (0.04) | 0.168 ± 0.026 | 0.391 ± 0.036 | 0.059 ± 0.007 | 0.411 ± 0.034 |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 0.167 ± 0.024 | 0.413 ± 0.034 | 0.051 ± 0.007 | 0.436 ± 0.023 |
| q3b_bf16_mean | 3B | bf16 | 10 (0.28) | 0.190 ± 0.025 | 0.431 ± 0.035 | 0.042 ± 0.006 | 0.452 ± 0.033 |
| q7b_4bit_mean | 7B | 4-bit | 11 (0.39) | 0.189 ± 0.025 | 0.440 ± 0.036 | 0.035 ± 0.004 | 0.452 ± 0.031 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| q0p5b_rand_mean (random weights) | 0.5B | fp32 | 0 (0.00) | 0.123 ± 0.020 | 0.294 ± 0.024 | 0.094 ± 0.010 | 0.312 ± 0.029 |
| rand_A_mean (random weights) | 1.5B | fp32 | 0 (0.00) | 0.107 ± 0.018 | 0.299 ± 0.028 | 0.084 ± 0.012 | 0.317 ± 0.023 |
| q3b_rand_bf16_mean (random weights) | 3B | bf16 | 0 (0.00) | 0.100 ± 0.015 | 0.283 ± 0.032 | 0.083 ± 0.012 | 0.319 ± 0.023 |
| letters_name | reference | n/a | n/a | 0.139 ± 0.020 | 0.358 ± 0.034 | 0.044 ± 0.007 | 0.402 ± 0.030 |
| chem_fp | reference | n/a | n/a | 0.531 ± 0.028 | 0.850 ± 0.014 | 0.003 ± 0.000 | 0.744 ± 0.019 |

### namefam20 (s0..s19), common test names, target iso

| model | size | precision | layer (rel) | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 21 (0.88) | 0.018 ± 0.007 | 0.068 ± 0.012 | 0.190 ± 0.015 | 0.241 ± 0.023 |
| base_A_mean | 1.5B | fp32 | 8 (0.29) | 0.025 ± 0.010 | 0.100 ± 0.018 | 0.148 ± 0.013 | 0.302 ± 0.026 |
| q3b_bf16_mean | 3B | bf16 | 14 (0.39) | 0.022 ± 0.011 | 0.096 ± 0.013 | 0.146 ± 0.014 | 0.312 ± 0.021 |
| q7b_4bit_mean | 7B | 4-bit | 7 (0.25) | 0.030 ± 0.008 | 0.114 ± 0.014 | 0.141 ± 0.012 | 0.331 ± 0.023 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| q0p5b_rand_mean (random weights) | 0.5B | fp32 | 0 (0.00) | 0.012 ± 0.006 | 0.068 ± 0.016 | 0.208 ± 0.016 | 0.191 ± 0.020 |
| rand_A_mean (random weights) | 1.5B | fp32 | 0 (0.00) | 0.019 ± 0.008 | 0.068 ± 0.016 | 0.215 ± 0.014 | 0.207 ± 0.015 |
| q3b_rand_bf16_mean (random weights) | 3B | bf16 | 0 (0.00) | 0.017 ± 0.009 | 0.072 ± 0.018 | 0.203 ± 0.015 | 0.195 ± 0.020 |
| letters_name | reference | n/a | n/a | 0.023 ± 0.010 | 0.085 ± 0.012 | 0.161 ± 0.012 | 0.317 ± 0.023 |
| chem_fp | reference | n/a | n/a | 0.032 ± 0.011 | 0.110 ± 0.023 | 0.109 ± 0.008 | 0.306 ± 0.033 |

### Combinations (ridge_concat)

Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons.

Ridge on concatenated train-fit PCA blocks; compare only within this table (the ridge pipeline scores letters_name lower than wproc does). Subset all; mean ± sd over the table's splits. rank_pct: lower is better.

#### struct v2 (s1..s4), target pom

| feature set | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|
| letters_name@named | 0.270 ± 0.015 | 0.560 ± 0.011 | 0.026 ± 0.001 | 0.424 ± 0.007 |
| letters_name+q0p5b_mean | 0.299 ± 0.011 | 0.607 ± 0.010 | 0.023 ± 0.001 | 0.452 ± 0.009 |
| letters_name+rand(q0p5b_mean) | 0.295 ± 0.014 | 0.595 ± 0.015 | 0.024 ± 0.001 | 0.443 ± 0.009 |
| letters_name+base_A_mean | 0.321 ± 0.018 | 0.629 ± 0.015 | 0.019 ± 0.001 | 0.469 ± 0.011 |
| letters_name+rand(base_A_mean) | 0.287 ± 0.019 | 0.595 ± 0.016 | 0.024 ± 0.002 | 0.437 ± 0.012 |
| letters_name+q3b_bf16_mean | 0.325 ± 0.018 | 0.629 ± 0.012 | 0.018 ± 0.000 | 0.475 ± 0.011 |
| letters_name+rand(q3b_bf16_mean) | 0.292 ± 0.013 | 0.590 ± 0.014 | 0.024 ± 0.001 | 0.440 ± 0.006 |
| letters_name+q7b_4bit_mean | 0.345 ± 0.012 | 0.654 ± 0.017 | 0.016 ± 0.001 | 0.494 ± 0.008 |
| letters_name+q14b_4bit_mean | pending | pending | pending | pending |
| chem_fp@named | 0.582 ± 0.029 | 0.888 ± 0.027 | 0.003 ± 0.001 | 0.690 ± 0.016 |
| chem_fp+q0p5b_mean | 0.597 ± 0.026 | 0.896 ± 0.011 | 0.002 ± 0.000 | 0.703 ± 0.014 |
| chem_fp+base_A_mean | 0.596 ± 0.030 | 0.894 ± 0.006 | 0.002 ± 0.000 | 0.702 ± 0.018 |
| chem_fp+q3b_bf16_mean | 0.604 ± 0.023 | 0.892 ± 0.018 | 0.002 ± 0.000 | 0.707 ± 0.013 |
| chem_fp+q7b_4bit_mean | 0.605 ± 0.026 | 0.903 ± 0.013 | 0.002 ± 0.000 | 0.709 ± 0.015 |
| chem_fp+q14b_4bit_mean | pending | pending | pending | pending |

#### struct v2 (s1..s4), target iso

| feature set | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|
| letters_name@named | 0.034 ± 0.005 | 0.122 ± 0.006 | 0.124 ± 0.005 | 0.238 ± 0.006 |
| letters_name+q0p5b_mean | 0.033 ± 0.006 | 0.134 ± 0.006 | 0.121 ± 0.002 | 0.243 ± 0.009 |
| letters_name+rand(q0p5b_mean) | 0.037 ± 0.002 | 0.128 ± 0.001 | 0.125 ± 0.003 | 0.247 ± 0.010 |
| letters_name+base_A_mean | 0.039 ± 0.007 | 0.134 ± 0.006 | 0.115 ± 0.004 | 0.252 ± 0.012 |
| letters_name+rand(base_A_mean) | 0.037 ± 0.005 | 0.133 ± 0.008 | 0.125 ± 0.004 | 0.244 ± 0.007 |
| letters_name+q3b_bf16_mean | 0.040 ± 0.004 | 0.140 ± 0.008 | 0.115 ± 0.004 | 0.254 ± 0.011 |
| letters_name+rand(q3b_bf16_mean) | 0.037 ± 0.005 | 0.130 ± 0.008 | 0.123 ± 0.004 | 0.244 ± 0.007 |
| letters_name+q7b_4bit_mean | 0.040 ± 0.009 | 0.145 ± 0.008 | 0.110 ± 0.005 | 0.257 ± 0.006 |
| letters_name+q14b_4bit_mean | pending | pending | pending | pending |
| chem_fp@named | 0.037 ± 0.004 | 0.162 ± 0.007 | 0.095 ± 0.003 | 0.273 ± 0.013 |
| chem_fp+q0p5b_mean | 0.043 ± 0.005 | 0.165 ± 0.005 | 0.095 ± 0.002 | 0.278 ± 0.009 |
| chem_fp+base_A_mean | 0.039 ± 0.004 | 0.168 ± 0.002 | 0.093 ± 0.002 | 0.274 ± 0.010 |
| chem_fp+q3b_bf16_mean | 0.046 ± 0.004 | 0.175 ± 0.002 | 0.093 ± 0.004 | 0.282 ± 0.009 |
| chem_fp+q7b_4bit_mean | 0.043 ± 0.002 | 0.173 ± 0.007 | 0.091 ± 0.004 | 0.279 ± 0.008 |
| chem_fp+q14b_4bit_mean | pending | pending | pending | pending |

#### namefam20 (s0..s19), target pom

| feature set | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|
| letters_name@named | 0.121 ± 0.013 | 0.317 ± 0.016 | 0.055 ± 0.004 | 0.306 ± 0.014 |
| letters_name+q0p5b_mean | 0.138 ± 0.014 | 0.353 ± 0.019 | 0.051 ± 0.004 | 0.327 ± 0.013 |
| letters_name+rand(q0p5b_mean) | 0.129 ± 0.010 | 0.335 ± 0.017 | 0.056 ± 0.005 | 0.312 ± 0.012 |
| letters_name+base_A_mean | 0.148 ± 0.015 | 0.370 ± 0.017 | 0.043 ± 0.004 | 0.337 ± 0.014 |
| letters_name+rand(base_A_mean) | 0.130 ± 0.010 | 0.330 ± 0.017 | 0.056 ± 0.005 | 0.315 ± 0.011 |
| letters_name+q3b_bf16_mean | 0.160 ± 0.013 | 0.387 ± 0.017 | 0.043 ± 0.004 | 0.350 ± 0.013 |
| letters_name+rand(q3b_bf16_mean) | 0.131 ± 0.013 | 0.339 ± 0.017 | 0.054 ± 0.005 | 0.316 ± 0.011 |
| letters_name+q7b_4bit_mean | 0.170 ± 0.014 | 0.406 ± 0.019 | 0.038 ± 0.004 | 0.359 ± 0.013 |
| letters_name+q14b_4bit_mean | pending | pending | pending | pending |
| chem_fp@named | 0.424 ± 0.017 | 0.721 ± 0.013 | 0.010 ± 0.001 | 0.582 ± 0.011 |
| chem_fp+q0p5b_mean | 0.411 ± 0.015 | 0.716 ± 0.013 | 0.011 ± 0.001 | 0.574 ± 0.010 |
| chem_fp+base_A_mean | 0.408 ± 0.019 | 0.715 ± 0.017 | 0.011 ± 0.002 | 0.570 ± 0.013 |
| chem_fp+q3b_bf16_mean | 0.416 ± 0.018 | 0.721 ± 0.019 | 0.011 ± 0.002 | 0.575 ± 0.015 |
| chem_fp+q7b_4bit_mean | 0.423 ± 0.016 | 0.730 ± 0.013 | 0.011 ± 0.002 | 0.580 ± 0.011 |
| chem_fp+q14b_4bit_mean | pending | pending | pending | pending |

#### namefam20 (s0..s19), target iso

| feature set | top1 | top5 | rank_pct | nn_jaccard |
|---|---|---|---|---|
| letters_name@named | 0.015 ± 0.002 | 0.066 ± 0.005 | 0.164 ± 0.006 | 0.225 ± 0.008 |
| letters_name+q0p5b_mean | 0.016 ± 0.002 | 0.068 ± 0.006 | 0.163 ± 0.005 | 0.228 ± 0.008 |
| letters_name+rand(q0p5b_mean) | 0.018 ± 0.003 | 0.069 ± 0.006 | 0.164 ± 0.006 | 0.228 ± 0.010 |
| letters_name+base_A_mean | 0.017 ± 0.002 | 0.073 ± 0.007 | 0.154 ± 0.006 | 0.234 ± 0.008 |
| letters_name+rand(base_A_mean) | 0.019 ± 0.003 | 0.071 ± 0.008 | 0.165 ± 0.006 | 0.228 ± 0.009 |
| letters_name+q3b_bf16_mean | 0.019 ± 0.003 | 0.076 ± 0.007 | 0.154 ± 0.007 | 0.237 ± 0.010 |
| letters_name+rand(q3b_bf16_mean) | 0.019 ± 0.003 | 0.072 ± 0.008 | 0.164 ± 0.006 | 0.228 ± 0.009 |
| letters_name+q7b_4bit_mean | 0.018 ± 0.002 | 0.077 ± 0.005 | 0.150 ± 0.006 | 0.238 ± 0.007 |
| letters_name+q14b_4bit_mean | pending | pending | pending | pending |
| chem_fp@named | 0.028 ± 0.004 | 0.103 ± 0.009 | 0.121 ± 0.005 | 0.259 ± 0.009 |
| chem_fp+q0p5b_mean | 0.024 ± 0.004 | 0.100 ± 0.009 | 0.128 ± 0.004 | 0.256 ± 0.009 |
| chem_fp+base_A_mean | 0.028 ± 0.004 | 0.104 ± 0.008 | 0.125 ± 0.005 | 0.265 ± 0.008 |
| chem_fp+q3b_bf16_mean | 0.028 ± 0.004 | 0.108 ± 0.008 | 0.127 ± 0.005 | 0.264 ± 0.008 |
| chem_fp+q7b_4bit_mean | 0.027 ± 0.004 | 0.110 ± 0.008 | 0.124 ± 0.005 | 0.263 ± 0.008 |
| chem_fp+q14b_4bit_mean | pending | pending | pending | pending |

## 2. Exploratory contrasts

Not part of the primary family. g: chem_fp+M vs chem_fp@named (all). a on all and systematic test names (the primary a is on common). Target pom; same rule, same tables.

| model | table | contrast | subset | metric | mean | hier CI | cluster CI | verdict |
|---|---|---|---|---|---|---|---|---|
| q0p5b_mean | struct v2 (s1..s4) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | top1 | +0.0148 | [-0.0005, +0.0302] | [+0.0009, +0.0287] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | top5 | +0.0078 | [-0.0095, +0.0282] | [-0.0004, +0.0161] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | all | top1 | -0.0224 | [-0.0387, -0.0047] | [-0.0383, -0.0076] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | all | top5 | -0.0649 | [-0.0809, -0.0495] | [-0.0804, -0.0498] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | systematic | top1 | -0.0426 | [-0.0630, -0.0202] | [-0.0617, -0.0242] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | systematic | top5 | -0.0915 | [-0.1092, -0.0748] | [-0.1102, -0.0750] | B better |
| q0p5b_mean | namefam20 (s0..s19) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | top1 | -0.0132 | [-0.0193, -0.0071] | [-0.0250, -0.0019] | B better |
| q0p5b_mean | namefam20 (s0..s19) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | top5 | -0.0046 | [-0.0096, +0.0005] | [-0.0155, +0.0059] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | all | top1 | -0.0132 | [-0.0195, -0.0076] | [-0.0243, -0.0022] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | all | top5 | -0.0388 | [-0.0491, -0.0285] | [-0.0571, -0.0216] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | systematic | top1 | -0.0264 | [-0.0330, -0.0193] | [-0.0382, -0.0140] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | systematic | top5 | -0.0608 | [-0.0711, -0.0499] | [-0.0818, -0.0392] | B better |
| base_A_mean | struct v2 (s1..s4) | g. chem_fp+base_A_mean vs chem_fp@named | all | top1 | +0.0138 | [-0.0008, +0.0281] | [-0.0004, +0.0286] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | g. chem_fp+base_A_mean vs chem_fp@named | all | top5 | +0.0063 | [-0.0101, +0.0272] | [-0.0015, +0.0148] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | all | top1 | +0.0010 | [-0.0163, +0.0172] | [-0.0151, +0.0176] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | all | top5 | -0.0345 | [-0.0534, -0.0143] | [-0.0505, -0.0186] | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | systematic | top1 | -0.0237 | [-0.0461, -0.0010] | [-0.0433, -0.0047] | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | systematic | top5 | -0.0648 | [-0.0846, -0.0443] | [-0.0835, -0.0472] | B better |
| base_A_mean | namefam20 (s0..s19) | g. chem_fp+base_A_mean vs chem_fp@named | all | top1 | -0.0168 | [-0.0227, -0.0108] | [-0.0284, -0.0052] | B better |
| base_A_mean | namefam20 (s0..s19) | g. chem_fp+base_A_mean vs chem_fp@named | all | top5 | -0.0063 | [-0.0124, -0.0003] | [-0.0177, +0.0041] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | all | top1 | -0.0014 | [-0.0082, +0.0053] | [-0.0131, +0.0104] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | all | top5 | -0.0162 | [-0.0265, -0.0051] | [-0.0331, +0.0008] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | systematic | top1 | -0.0104 | [-0.0180, -0.0024] | [-0.0235, +0.0042] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | systematic | top5 | -0.0381 | [-0.0492, -0.0270] | [-0.0585, -0.0169] | B better |
| q3b_bf16_mean | struct v2 (s1..s4) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | top1 | +0.0214 | [+0.0040, +0.0371] | [+0.0077, +0.0348] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | top5 | +0.0038 | [-0.0116, +0.0202] | [-0.0045, +0.0123] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | all | top1 | +0.0197 | [-0.0053, +0.0446] | [+0.0029, +0.0356] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | all | top5 | -0.0224 | [-0.0420, -0.0040] | [-0.0392, -0.0062] | B better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | systematic | top1 | -0.0042 | [-0.0358, +0.0297] | [-0.0234, +0.0146] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | systematic | top5 | -0.0575 | [-0.0760, -0.0389] | [-0.0758, -0.0393] | B better |
| q3b_bf16_mean | namefam20 (s0..s19) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | top1 | -0.0082 | [-0.0157, -0.0010] | [-0.0190, +0.0026] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | top5 | -0.0002 | [-0.0061, +0.0057] | [-0.0111, +0.0111] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | all | top1 | +0.0106 | [+0.0034, +0.0178] | [-0.0022, +0.0237] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | all | top5 | +0.0082 | [-0.0009, +0.0171] | [-0.0101, +0.0262] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | systematic | top1 | -0.0019 | [-0.0105, +0.0063] | [-0.0156, +0.0130] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | systematic | top5 | -0.0118 | [-0.0220, -0.0015] | [-0.0323, +0.0093] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | top1 | +0.0227 | [+0.0063, +0.0390] | [+0.0092, +0.0362] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | top5 | +0.0149 | [-0.0007, +0.0313] | [+0.0067, +0.0236] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | all | top1 | +0.0244 | [+0.0016, +0.0470] | [+0.0073, +0.0412] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | all | top5 | +0.0013 | [-0.0171, +0.0194] | [-0.0161, +0.0176] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | systematic | top1 | -0.0017 | [-0.0281, +0.0246] | [-0.0218, +0.0177] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | systematic | top5 | -0.0332 | [-0.0536, -0.0123] | [-0.0524, -0.0140] | B better |
| q7b_4bit_mean | namefam20 (s0..s19) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | top1 | -0.0014 | [-0.0080, +0.0051] | [-0.0130, +0.0101] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | top5 | +0.0089 | [+0.0044, +0.0132] | [-0.0021, +0.0198] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | all | top1 | +0.0201 | [+0.0131, +0.0273] | [+0.0075, +0.0338] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | all | top5 | +0.0296 | [+0.0209, +0.0379] | [+0.0108, +0.0500] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | systematic | top1 | +0.0110 | [+0.0034, +0.0187] | [-0.0038, +0.0258] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | systematic | top5 | +0.0137 | [+0.0045, +0.0232] | [-0.0099, +0.0355] | no reliable difference |
| q14b_4bit_mean | pending (no per-query file) | | | | | | | |

## 2b. All-metric contrasts (descriptive)

Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons.

Every ladder contrast on all four metrics and both targets, same rule and tables as section 2. Mean is raw A minus B; for rank_pct a negative mean favours A. rank_pct: lower is better.

The pom top1 and top5 cells of the primary contrasts repeat section 0, which is authoritative and also carries the robustness verdict.

| model | table | contrast | subset | target | metric | mean | hier CI | cluster CI | verdict |
|---|---|---|---|---|---|---|---|---|---|
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | all | pom | top1 | -0.0224 | [-0.0387, -0.0047] | [-0.0383, -0.0076] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | all | pom | top5 | -0.0649 | [-0.0809, -0.0495] | [-0.0804, -0.0498] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | all | pom | rank_pct | +0.0084 | [+0.0054, +0.0115] | [+0.0059, +0.0112] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | all | pom | nn_jaccard | -0.0244 | [-0.0388, -0.0094] | [-0.0381, -0.0108] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | all | iso | top1 | -0.0111 | [-0.0185, -0.0033] | [-0.0186, -0.0040] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | all | iso | top5 | -0.0307 | [-0.0423, -0.0191] | [-0.0428, -0.0189] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | all | iso | rank_pct | +0.0271 | [+0.0210, +0.0332] | [+0.0206, +0.0341] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | all | iso | nn_jaccard | -0.0278 | [-0.0373, -0.0180] | [-0.0366, -0.0192] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | common | pom | top1 | +0.0369 | [+0.0093, +0.0646] | [+0.0121, +0.0623] | A better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | common | pom | top5 | +0.0111 | [-0.0279, +0.0471] | [-0.0198, +0.0390] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | common | pom | rank_pct | +0.0113 | [+0.0042, +0.0183] | [+0.0041, +0.0186] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | common | pom | nn_jaccard | +0.0231 | [-0.0083, +0.0538] | [-0.0010, +0.0464] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | common | iso | top1 | -0.0097 | [-0.0247, +0.0052] | [-0.0227, +0.0036] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | common | iso | top5 | -0.0346 | [-0.0715, -0.0006] | [-0.0595, -0.0109] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | common | iso | rank_pct | +0.0324 | [+0.0167, +0.0490] | [+0.0186, +0.0470] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | common | iso | nn_jaccard | -0.0212 | [-0.0436, +0.0024] | [-0.0404, -0.0016] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | systematic | pom | top1 | -0.0426 | [-0.0630, -0.0202] | [-0.0617, -0.0242] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | systematic | pom | top5 | -0.0915 | [-0.1092, -0.0748] | [-0.1102, -0.0750] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | systematic | pom | rank_pct | +0.0073 | [+0.0047, +0.0102] | [+0.0047, +0.0100] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | systematic | pom | nn_jaccard | -0.0406 | [-0.0562, -0.0238] | [-0.0576, -0.0241] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | systematic | iso | top1 | -0.0116 | [-0.0207, -0.0023] | [-0.0202, -0.0035] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | systematic | iso | top5 | -0.0302 | [-0.0450, -0.0144] | [-0.0435, -0.0172] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | systematic | iso | rank_pct | +0.0254 | [+0.0189, +0.0320] | [+0.0182, +0.0334] | B better |
| q0p5b_mean | struct v2 (s1..s4) | a. q0p5b_mean vs letters_name | systematic | iso | nn_jaccard | -0.0307 | [-0.0428, -0.0184] | [-0.0403, -0.0212] | B better |
| q0p5b_mean | struct v2 (s1..s4) | d. letters_name+q0p5b_mean vs letters_name@named | all | pom | top1 | +0.0290 | [+0.0145, +0.0439] | [+0.0187, +0.0396] | A better |
| q0p5b_mean | struct v2 (s1..s4) | d. letters_name+q0p5b_mean vs letters_name@named | all | pom | top5 | +0.0471 | [+0.0367, +0.0578] | [+0.0367, +0.0575] | A better |
| q0p5b_mean | struct v2 (s1..s4) | d. letters_name+q0p5b_mean vs letters_name@named | all | pom | rank_pct | -0.0033 | [-0.0056, -0.0014] | [-0.0047, -0.0019] | A better |
| q0p5b_mean | struct v2 (s1..s4) | d. letters_name+q0p5b_mean vs letters_name@named | all | pom | nn_jaccard | +0.0276 | [+0.0160, +0.0399] | [+0.0183, +0.0366] | A better |
| q0p5b_mean | struct v2 (s1..s4) | d. letters_name+q0p5b_mean vs letters_name@named | all | iso | top1 | -0.0008 | [-0.0063, +0.0045] | [-0.0053, +0.0038] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | d. letters_name+q0p5b_mean vs letters_name@named | all | iso | top5 | +0.0123 | [+0.0023, +0.0225] | [+0.0053, +0.0199] | A better |
| q0p5b_mean | struct v2 (s1..s4) | d. letters_name+q0p5b_mean vs letters_name@named | all | iso | rank_pct | -0.0028 | [-0.0075, +0.0014] | [-0.0053, -0.0003] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | d. letters_name+q0p5b_mean vs letters_name@named | all | iso | nn_jaccard | +0.0045 | [-0.0021, +0.0110] | [-0.0007, +0.0096] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | pom | top1 | +0.0045 | [-0.0073, +0.0164] | [-0.0049, +0.0148] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | pom | top5 | +0.0118 | [+0.0015, +0.0233] | [+0.0026, +0.0214] | A better |
| q0p5b_mean | struct v2 (s1..s4) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | pom | rank_pct | -0.0017 | [-0.0041, +0.0003] | [-0.0034, -0.0002] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | pom | nn_jaccard | +0.0094 | [-0.0025, +0.0229] | [+0.0009, +0.0185] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | iso | top1 | -0.0038 | [-0.0108, +0.0028] | [-0.0086, +0.0010] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | iso | top5 | +0.0058 | [-0.0030, +0.0144] | [-0.0016, +0.0134] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | iso | rank_pct | -0.0036 | [-0.0076, +0.0005] | [-0.0063, -0.0008] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | iso | nn_jaccard | -0.0039 | [-0.0130, +0.0055] | [-0.0096, +0.0018] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | pom | top1 | +0.0148 | [-0.0005, +0.0302] | [+0.0009, +0.0287] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | pom | top5 | +0.0078 | [-0.0095, +0.0282] | [-0.0004, +0.0161] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | pom | rank_pct | -0.0003 | [-0.0010, +0.0001] | [-0.0006, -0.0001] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | pom | nn_jaccard | +0.0133 | [+0.0016, +0.0247] | [+0.0027, +0.0240] | A better |
| q0p5b_mean | struct v2 (s1..s4) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | iso | top1 | +0.0053 | [-0.0017, +0.0121] | [-0.0006, +0.0111] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | iso | top5 | +0.0035 | [-0.0083, +0.0163] | [-0.0067, +0.0137] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | iso | rank_pct | +0.0002 | [-0.0020, +0.0022] | [-0.0022, +0.0024] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | iso | nn_jaccard | +0.0059 | [-0.0017, +0.0135] | [-0.0009, +0.0124] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | all | pom | top1 | -0.0234 | [-0.0410, -0.0058] | [-0.0370, -0.0097] | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | all | pom | top5 | -0.0304 | [-0.0487, -0.0116] | [-0.0451, -0.0160] | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | all | pom | rank_pct | +0.0050 | [+0.0026, +0.0073] | [+0.0024, +0.0077] | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | all | pom | nn_jaccard | -0.0224 | [-0.0363, -0.0076] | [-0.0343, -0.0100] | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | all | iso | top1 | -0.0083 | [-0.0185, +0.0018] | [-0.0143, -0.0023] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | all | iso | top5 | -0.0161 | [-0.0286, -0.0037] | [-0.0271, -0.0047] | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | all | iso | rank_pct | +0.0204 | [+0.0115, +0.0292] | [+0.0145, +0.0265] | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | all | iso | nn_jaccard | -0.0188 | [-0.0302, -0.0058] | [-0.0262, -0.0117] | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | common | pom | top1 | -0.0333 | [-0.0656, +0.0017] | [-0.0606, -0.0072] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | common | pom | top5 | -0.0392 | [-0.0756, -0.0030] | [-0.0682, -0.0106] | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | common | pom | rank_pct | +0.0059 | [-0.0030, +0.0143] | [-0.0026, +0.0150] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | common | pom | nn_jaccard | -0.0407 | [-0.0683, -0.0117] | [-0.0652, -0.0169] | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | common | iso | top1 | -0.0169 | [-0.0339, +0.0004] | [-0.0301, -0.0035] | no reliable difference |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | common | iso | top5 | -0.0249 | [-0.0467, -0.0015] | [-0.0498, -0.0010] | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | common | iso | rank_pct | +0.0291 | [+0.0168, +0.0431] | [+0.0163, +0.0425] | B better |
| q0p5b_mean | struct v2 (s1..s4) | h. q0p5b_mean vs base_A_mean | common | iso | nn_jaccard | -0.0275 | [-0.0481, -0.0067] | [-0.0453, -0.0098] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | all | pom | top1 | -0.0132 | [-0.0195, -0.0076] | [-0.0243, -0.0022] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | all | pom | top5 | -0.0388 | [-0.0491, -0.0285] | [-0.0571, -0.0216] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | all | pom | rank_pct | +0.0210 | [+0.0192, +0.0229] | [+0.0173, +0.0249] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | all | pom | nn_jaccard | -0.0239 | [-0.0304, -0.0174] | [-0.0343, -0.0132] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | all | iso | top1 | -0.0031 | [-0.0056, -0.0004] | [-0.0075, +0.0013] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | all | iso | top5 | -0.0094 | [-0.0139, -0.0046] | [-0.0195, +0.0003] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | all | iso | rank_pct | +0.0317 | [+0.0282, +0.0352] | [+0.0231, +0.0399] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | all | iso | nn_jaccard | -0.0360 | [-0.0405, -0.0312] | [-0.0447, -0.0273] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | common | pom | top1 | +0.0295 | [+0.0164, +0.0434] | [+0.0079, +0.0512] | A better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | common | pom | top5 | +0.0329 | [+0.0133, +0.0511] | [-0.0009, +0.0668] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | common | pom | rank_pct | +0.0154 | [+0.0118, +0.0195] | [+0.0078, +0.0232] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | common | pom | nn_jaccard | +0.0090 | [-0.0064, +0.0239] | [-0.0104, +0.0284] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | common | iso | top1 | -0.0054 | [-0.0116, +0.0011] | [-0.0161, +0.0042] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | common | iso | top5 | -0.0168 | [-0.0283, -0.0064] | [-0.0376, +0.0026] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | common | iso | rank_pct | +0.0289 | [+0.0212, +0.0366] | [+0.0125, +0.0461] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | common | iso | nn_jaccard | -0.0760 | [-0.0899, -0.0629] | [-0.1010, -0.0522] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | systematic | pom | top1 | -0.0264 | [-0.0330, -0.0193] | [-0.0382, -0.0140] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | systematic | pom | top5 | -0.0608 | [-0.0711, -0.0499] | [-0.0818, -0.0392] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | systematic | pom | rank_pct | +0.0227 | [+0.0207, +0.0250] | [+0.0185, +0.0274] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | systematic | pom | nn_jaccard | -0.0340 | [-0.0411, -0.0271] | [-0.0452, -0.0219] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | systematic | iso | top1 | -0.0024 | [-0.0053, +0.0005] | [-0.0073, +0.0022] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | systematic | iso | top5 | -0.0071 | [-0.0126, -0.0016] | [-0.0184, +0.0048] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | systematic | iso | rank_pct | +0.0325 | [+0.0288, +0.0362] | [+0.0229, +0.0417] | B better |
| q0p5b_mean | namefam20 (s0..s19) | a. q0p5b_mean vs letters_name | systematic | iso | nn_jaccard | -0.0238 | [-0.0282, -0.0192] | [-0.0318, -0.0156] | B better |
| q0p5b_mean | namefam20 (s0..s19) | d. letters_name+q0p5b_mean vs letters_name@named | all | pom | top1 | +0.0172 | [+0.0127, +0.0217] | [+0.0108, +0.0235] | A better |
| q0p5b_mean | namefam20 (s0..s19) | d. letters_name+q0p5b_mean vs letters_name@named | all | pom | top5 | +0.0360 | [+0.0297, +0.0422] | [+0.0275, +0.0445] | A better |
| q0p5b_mean | namefam20 (s0..s19) | d. letters_name+q0p5b_mean vs letters_name@named | all | pom | rank_pct | -0.0043 | [-0.0056, -0.0031] | [-0.0063, -0.0025] | A better |
| q0p5b_mean | namefam20 (s0..s19) | d. letters_name+q0p5b_mean vs letters_name@named | all | pom | nn_jaccard | +0.0207 | [+0.0165, +0.0249] | [+0.0146, +0.0265] | A better |
| q0p5b_mean | namefam20 (s0..s19) | d. letters_name+q0p5b_mean vs letters_name@named | all | iso | top1 | +0.0005 | [-0.0013, +0.0025] | [-0.0022, +0.0031] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | d. letters_name+q0p5b_mean vs letters_name@named | all | iso | top5 | +0.0025 | [-0.0005, +0.0054] | [-0.0020, +0.0070] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | d. letters_name+q0p5b_mean vs letters_name@named | all | iso | rank_pct | -0.0009 | [-0.0025, +0.0008] | [-0.0036, +0.0020] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | d. letters_name+q0p5b_mean vs letters_name@named | all | iso | nn_jaccard | +0.0028 | [+0.0005, +0.0051] | [-0.0005, +0.0063] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | pom | top1 | +0.0096 | [+0.0053, +0.0144] | [+0.0034, +0.0156] | A better |
| q0p5b_mean | namefam20 (s0..s19) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | pom | top5 | +0.0175 | [+0.0110, +0.0237] | [+0.0085, +0.0263] | A better |
| q0p5b_mean | namefam20 (s0..s19) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | pom | rank_pct | -0.0053 | [-0.0066, -0.0040] | [-0.0074, -0.0031] | A better |
| q0p5b_mean | namefam20 (s0..s19) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | pom | nn_jaccard | +0.0148 | [+0.0106, +0.0192] | [+0.0092, +0.0203] | A better |
| q0p5b_mean | namefam20 (s0..s19) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | iso | top1 | -0.0017 | [-0.0039, +0.0005] | [-0.0043, +0.0009] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | iso | top5 | -0.0002 | [-0.0036, +0.0032] | [-0.0055, +0.0046] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | iso | rank_pct | -0.0009 | [-0.0026, +0.0008] | [-0.0038, +0.0019] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean | all | iso | nn_jaccard | -0.0002 | [-0.0030, +0.0027] | [-0.0036, +0.0035] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | pom | top1 | -0.0132 | [-0.0193, -0.0071] | [-0.0250, -0.0019] | B better |
| q0p5b_mean | namefam20 (s0..s19) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | pom | top5 | -0.0046 | [-0.0096, +0.0005] | [-0.0155, +0.0059] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | pom | rank_pct | +0.0014 | [+0.0010, +0.0017] | [+0.0008, +0.0020] | B better |
| q0p5b_mean | namefam20 (s0..s19) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | pom | nn_jaccard | -0.0074 | [-0.0124, -0.0026] | [-0.0172, +0.0023] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | iso | top1 | -0.0037 | [-0.0067, -0.0002] | [-0.0082, +0.0009] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | iso | top5 | -0.0030 | [-0.0084, +0.0026] | [-0.0110, +0.0055] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | iso | rank_pct | +0.0068 | [+0.0051, +0.0084] | [+0.0041, +0.0096] | B better |
| q0p5b_mean | namefam20 (s0..s19) | g. chem_fp+q0p5b_mean vs chem_fp@named | all | iso | nn_jaccard | -0.0034 | [-0.0074, +0.0009] | [-0.0088, +0.0020] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | all | pom | top1 | -0.0119 | [-0.0179, -0.0061] | [-0.0226, -0.0009] | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | all | pom | top5 | -0.0226 | [-0.0324, -0.0128] | [-0.0375, -0.0075] | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | all | pom | rank_pct | +0.0074 | [+0.0056, +0.0091] | [+0.0035, +0.0114] | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | all | pom | nn_jaccard | -0.0203 | [-0.0262, -0.0141] | [-0.0305, -0.0104] | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | all | iso | top1 | -0.0039 | [-0.0064, -0.0014] | [-0.0084, +0.0005] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | all | iso | top5 | -0.0137 | [-0.0182, -0.0089] | [-0.0235, -0.0040] | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | all | iso | rank_pct | +0.0179 | [+0.0148, +0.0208] | [+0.0103, +0.0256] | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | all | iso | nn_jaccard | -0.0245 | [-0.0286, -0.0203] | [-0.0323, -0.0167] | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | common | pom | top1 | +0.0013 | [-0.0142, +0.0174] | [-0.0239, +0.0254] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | common | pom | top5 | -0.0222 | [-0.0415, -0.0026] | [-0.0530, +0.0083] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | common | pom | rank_pct | +0.0086 | [+0.0046, +0.0128] | [+0.0008, +0.0155] | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | common | pom | nn_jaccard | -0.0250 | [-0.0419, -0.0085] | [-0.0479, -0.0028] | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | common | iso | top1 | -0.0076 | [-0.0139, -0.0013] | [-0.0216, +0.0042] | no reliable difference |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | common | iso | top5 | -0.0319 | [-0.0434, -0.0207] | [-0.0546, -0.0126] | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | common | iso | rank_pct | +0.0425 | [+0.0346, +0.0503] | [+0.0268, +0.0590] | B better |
| q0p5b_mean | namefam20 (s0..s19) | h. q0p5b_mean vs base_A_mean | common | iso | nn_jaccard | -0.0607 | [-0.0724, -0.0490] | [-0.0852, -0.0386] | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | all | pom | top1 | +0.0010 | [-0.0163, +0.0172] | [-0.0151, +0.0176] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | all | pom | top5 | -0.0345 | [-0.0534, -0.0143] | [-0.0505, -0.0186] | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | all | pom | rank_pct | +0.0034 | [+0.0008, +0.0063] | [+0.0006, +0.0062] | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | all | pom | nn_jaccard | -0.0020 | [-0.0204, +0.0139] | [-0.0161, +0.0121] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | all | iso | top1 | -0.0028 | [-0.0111, +0.0057] | [-0.0102, +0.0041] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | all | iso | top5 | -0.0146 | [-0.0254, -0.0030] | [-0.0257, -0.0029] | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | all | iso | rank_pct | +0.0067 | [-0.0011, +0.0146] | [+0.0006, +0.0127] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | all | iso | nn_jaccard | -0.0090 | [-0.0186, +0.0014] | [-0.0173, -0.0009] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | pom | top1 | +0.0702 | [+0.0414, +0.0981] | [+0.0419, +0.0991] | A better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | pom | top5 | +0.0503 | [+0.0130, +0.0894] | [+0.0195, +0.0806] | A better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | pom | rank_pct | +0.0054 | [-0.0043, +0.0160] | [-0.0026, +0.0136] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | pom | nn_jaccard | +0.0638 | [+0.0343, +0.0930] | [+0.0367, +0.0905] | A better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | iso | top1 | +0.0072 | [-0.0075, +0.0218] | [-0.0056, +0.0205] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | iso | top5 | -0.0097 | [-0.0396, +0.0196] | [-0.0329, +0.0144] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | iso | rank_pct | +0.0033 | [-0.0117, +0.0171] | [-0.0106, +0.0168] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | iso | nn_jaccard | +0.0063 | [-0.0152, +0.0268] | [-0.0101, +0.0248] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | systematic | pom | top1 | -0.0237 | [-0.0461, -0.0010] | [-0.0433, -0.0047] | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | systematic | pom | top5 | -0.0648 | [-0.0846, -0.0443] | [-0.0835, -0.0472] | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | systematic | pom | rank_pct | +0.0028 | [+0.0009, +0.0046] | [+0.0002, +0.0051] | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | systematic | pom | nn_jaccard | -0.0254 | [-0.0447, -0.0065] | [-0.0419, -0.0085] | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | systematic | iso | top1 | -0.0064 | [-0.0151, +0.0022] | [-0.0147, +0.0014] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | systematic | iso | top5 | -0.0169 | [-0.0343, -0.0001] | [-0.0298, -0.0034] | B better |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | systematic | iso | rank_pct | +0.0080 | [-0.0007, +0.0182] | [+0.0015, +0.0153] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | systematic | iso | nn_jaccard | -0.0149 | [-0.0266, -0.0034] | [-0.0239, -0.0062] | B better |
| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | pom | top1 | +0.0508 | [+0.0379, +0.0634] | [+0.0402, +0.0621] | A better |
| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | pom | top5 | +0.0697 | [+0.0553, +0.0836] | [+0.0582, +0.0814] | A better |
| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | pom | rank_pct | -0.0066 | [-0.0084, -0.0049] | [-0.0083, -0.0049] | A better |
| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | pom | nn_jaccard | +0.0451 | [+0.0353, +0.0552] | [+0.0354, +0.0550] | A better |
| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | iso | top1 | +0.0048 | [-0.0003, +0.0098] | [+0.0002, +0.0096] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | iso | top5 | +0.0128 | [+0.0035, +0.0227] | [+0.0051, +0.0209] | A better |
| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | iso | rank_pct | -0.0092 | [-0.0127, -0.0058] | [-0.0118, -0.0066] | A better |
| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | iso | nn_jaccard | +0.0139 | [+0.0066, +0.0211] | [+0.0087, +0.0193] | A better |
| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | pom | top1 | +0.0345 | [+0.0209, +0.0486] | [+0.0227, +0.0459] | A better |
| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | pom | top5 | +0.0340 | [+0.0203, +0.0503] | [+0.0233, +0.0443] | A better |
| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | pom | rank_pct | -0.0051 | [-0.0074, -0.0030] | [-0.0072, -0.0031] | A better |
| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | pom | nn_jaccard | +0.0319 | [+0.0203, +0.0436] | [+0.0214, +0.0421] | A better |
| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | iso | top1 | +0.0015 | [-0.0048, +0.0079] | [-0.0040, +0.0072] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | iso | top5 | +0.0018 | [-0.0068, +0.0113] | [-0.0066, +0.0096] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | iso | rank_pct | -0.0108 | [-0.0140, -0.0075] | [-0.0136, -0.0080] | A better |
| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | iso | nn_jaccard | +0.0085 | [+0.0002, +0.0168] | [+0.0027, +0.0146] | A better |
| base_A_mean | struct v2 (s1..s4) | g. chem_fp+base_A_mean vs chem_fp@named | all | pom | top1 | +0.0138 | [-0.0008, +0.0281] | [-0.0004, +0.0286] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | g. chem_fp+base_A_mean vs chem_fp@named | all | pom | top5 | +0.0063 | [-0.0101, +0.0272] | [-0.0015, +0.0148] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | g. chem_fp+base_A_mean vs chem_fp@named | all | pom | rank_pct | -0.0005 | [-0.0011, -0.00004] | [-0.0007, -0.0002] | A better |
| base_A_mean | struct v2 (s1..s4) | g. chem_fp+base_A_mean vs chem_fp@named | all | pom | nn_jaccard | +0.0126 | [-0.0002, +0.0262] | [+0.0015, +0.0243] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | g. chem_fp+base_A_mean vs chem_fp@named | all | iso | top1 | +0.0020 | [-0.0043, +0.0088] | [-0.0041, +0.0082] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | g. chem_fp+base_A_mean vs chem_fp@named | all | iso | top5 | +0.0068 | [-0.0038, +0.0175] | [-0.0035, +0.0168] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | g. chem_fp+base_A_mean vs chem_fp@named | all | iso | rank_pct | -0.0016 | [-0.0038, +0.0008] | [-0.0040, +0.0007] | no reliable difference |
| base_A_mean | struct v2 (s1..s4) | g. chem_fp+base_A_mean vs chem_fp@named | all | iso | nn_jaccard | +0.0020 | [-0.0047, +0.0089] | [-0.0049, +0.0088] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | all | pom | top1 | -0.0014 | [-0.0082, +0.0053] | [-0.0131, +0.0104] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | all | pom | top5 | -0.0162 | [-0.0265, -0.0051] | [-0.0331, +0.0008] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | all | pom | rank_pct | +0.0137 | [+0.0116, +0.0156] | [+0.0094, +0.0182] | B better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | all | pom | nn_jaccard | -0.0037 | [-0.0104, +0.0031] | [-0.0148, +0.0079] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | all | iso | top1 | +0.0008 | [-0.0018, +0.0035] | [-0.0047, +0.0060] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | all | iso | top5 | +0.0044 | [-0.0007, +0.0093] | [-0.0060, +0.0143] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | all | iso | rank_pct | +0.0138 | [+0.0106, +0.0169] | [+0.0060, +0.0215] | B better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | all | iso | nn_jaccard | -0.0115 | [-0.0159, -0.0071] | [-0.0191, -0.0043] | B better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | pom | top1 | +0.0282 | [+0.0137, +0.0421] | [+0.0049, +0.0533] | A better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | pom | top5 | +0.0551 | [+0.0348, +0.0744] | [+0.0240, +0.0863] | A better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | pom | rank_pct | +0.0068 | [+0.0027, +0.0110] | [-0.0012, +0.0172] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | pom | nn_jaccard | +0.0340 | [+0.0199, +0.0478] | [+0.0122, +0.0574] | A better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | iso | top1 | +0.0023 | [-0.0040, +0.0090] | [-0.0076, +0.0122] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | iso | top5 | +0.0150 | [+0.0040, +0.0257] | [-0.0052, +0.0367] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | iso | rank_pct | -0.0136 | [-0.0203, -0.0069] | [-0.0262, -0.0006] | A better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | iso | nn_jaccard | -0.0154 | [-0.0279, -0.0026] | [-0.0342, +0.0031] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | systematic | pom | top1 | -0.0104 | [-0.0180, -0.0024] | [-0.0235, +0.0042] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | systematic | pom | top5 | -0.0381 | [-0.0492, -0.0270] | [-0.0585, -0.0169] | B better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | systematic | pom | rank_pct | +0.0158 | [+0.0135, +0.0179] | [+0.0110, +0.0208] | B better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | systematic | pom | nn_jaccard | -0.0151 | [-0.0226, -0.0073] | [-0.0274, -0.0015] | B better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | systematic | iso | top1 | +0.0004 | [-0.0024, +0.0033] | [-0.0054, +0.0069] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | systematic | iso | top5 | +0.0011 | [-0.0045, +0.0070] | [-0.0103, +0.0134] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | systematic | iso | rank_pct | +0.0222 | [+0.0186, +0.0256] | [+0.0125, +0.0315] | B better |
| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | systematic | iso | nn_jaccard | -0.0104 | [-0.0145, -0.0063] | [-0.0177, -0.0026] | B better |
| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | pom | top1 | +0.0268 | [+0.0220, +0.0318] | [+0.0196, +0.0342] | A better |
| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | pom | top5 | +0.0530 | [+0.0464, +0.0595] | [+0.0433, +0.0634] | A better |
| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | pom | rank_pct | -0.0122 | [-0.0133, -0.0112] | [-0.0144, -0.0104] | A better |
| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | pom | nn_jaccard | +0.0310 | [+0.0269, +0.0350] | [+0.0243, +0.0379] | A better |
| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | iso | top1 | +0.0017 | [-0.0004, +0.0036] | [-0.0009, +0.0044] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | iso | top5 | +0.0076 | [+0.0040, +0.0110] | [+0.0023, +0.0131] | A better |
| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | iso | rank_pct | -0.0101 | [-0.0117, -0.0086] | [-0.0129, -0.0073] | A better |
| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | iso | nn_jaccard | +0.0089 | [+0.0066, +0.0111] | [+0.0054, +0.0124] | A better |
| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | pom | top1 | +0.0175 | [+0.0129, +0.0229] | [+0.0094, +0.0255] | A better |
| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | pom | top5 | +0.0393 | [+0.0332, +0.0459] | [+0.0286, +0.0502] | A better |
| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | pom | rank_pct | -0.0133 | [-0.0144, -0.0122] | [-0.0158, -0.0108] | A better |
| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | pom | nn_jaccard | +0.0220 | [+0.0177, +0.0266] | [+0.0153, +0.0290] | A better |
| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | iso | top1 | -0.0015 | [-0.0037, +0.0007] | [-0.0049, +0.0017] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | iso | top5 | +0.0022 | [-0.0017, +0.0058] | [-0.0040, +0.0083] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | iso | rank_pct | -0.0109 | [-0.0127, -0.0091] | [-0.0141, -0.0079] | A better |
| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | iso | nn_jaccard | +0.0059 | [+0.0031, +0.0087] | [+0.0018, +0.0101] | A better |
| base_A_mean | namefam20 (s0..s19) | g. chem_fp+base_A_mean vs chem_fp@named | all | pom | top1 | -0.0168 | [-0.0227, -0.0108] | [-0.0284, -0.0052] | B better |
| base_A_mean | namefam20 (s0..s19) | g. chem_fp+base_A_mean vs chem_fp@named | all | pom | top5 | -0.0063 | [-0.0124, -0.0003] | [-0.0177, +0.0041] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | g. chem_fp+base_A_mean vs chem_fp@named | all | pom | rank_pct | +0.0007 | [+0.0004, +0.0011] | [+0.0001, +0.0014] | B better |
| base_A_mean | namefam20 (s0..s19) | g. chem_fp+base_A_mean vs chem_fp@named | all | pom | nn_jaccard | -0.0114 | [-0.0166, -0.0062] | [-0.0212, -0.0022] | B better |
| base_A_mean | namefam20 (s0..s19) | g. chem_fp+base_A_mean vs chem_fp@named | all | iso | top1 | +0.0008 | [-0.0026, +0.0042] | [-0.0036, +0.0052] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | g. chem_fp+base_A_mean vs chem_fp@named | all | iso | top5 | +0.0010 | [-0.0039, +0.0060] | [-0.0066, +0.0088] | no reliable difference |
| base_A_mean | namefam20 (s0..s19) | g. chem_fp+base_A_mean vs chem_fp@named | all | iso | rank_pct | +0.0043 | [+0.0028, +0.0056] | [+0.0015, +0.0071] | B better |
| base_A_mean | namefam20 (s0..s19) | g. chem_fp+base_A_mean vs chem_fp@named | all | iso | nn_jaccard | +0.0059 | [+0.0020, +0.0099] | [+0.0009, +0.0110] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | all | pom | top1 | +0.0197 | [-0.0053, +0.0446] | [+0.0029, +0.0356] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | all | pom | top5 | -0.0224 | [-0.0420, -0.0040] | [-0.0392, -0.0062] | B better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | all | pom | rank_pct | +0.0001 | [-0.0024, +0.0026] | [-0.0021, +0.0025] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | all | pom | nn_jaccard | +0.0150 | [-0.0092, +0.0371] | [+0.0004, +0.0283] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | all | iso | top1 | -0.0065 | [-0.0131, +0.0003] | [-0.0139, +0.0008] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | all | iso | top5 | -0.0103 | [-0.0224, +0.0022] | [-0.0228, +0.0015] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | all | iso | rank_pct | +0.0044 | [-0.0022, +0.0121] | [-0.0016, +0.0104] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | all | iso | nn_jaccard | -0.0092 | [-0.0187, -0.0001] | [-0.0179, -0.0007] | B better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | common | pom | top1 | +0.0858 | [+0.0542, +0.1159] | [+0.0577, +0.1149] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | common | pom | top5 | +0.0773 | [+0.0400, +0.1128] | [+0.0458, +0.1083] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | common | pom | rank_pct | -0.0058 | [-0.0126, +0.0010] | [-0.0128, +0.0012] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | common | pom | nn_jaccard | +0.0883 | [+0.0563, +0.1213] | [+0.0614, +0.1149] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | common | iso | top1 | +0.0031 | [-0.0088, +0.0160] | [-0.0095, +0.0167] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | common | iso | top5 | +0.0123 | [-0.0158, +0.0402] | [-0.0161, +0.0385] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | common | iso | rank_pct | -0.0052 | [-0.0198, +0.0101] | [-0.0182, +0.0081] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | common | iso | nn_jaccard | +0.0225 | [+0.0051, +0.0409] | [+0.0053, +0.0406] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | systematic | pom | top1 | -0.0042 | [-0.0358, +0.0297] | [-0.0234, +0.0146] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | systematic | pom | top5 | -0.0575 | [-0.0760, -0.0389] | [-0.0758, -0.0393] | B better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | systematic | pom | rank_pct | +0.0022 | [+0.0003, +0.0043] | [+0.0003, +0.0042] | B better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | systematic | pom | nn_jaccard | -0.0113 | [-0.0389, +0.0166] | [-0.0282, +0.0053] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | systematic | iso | top1 | -0.0099 | [-0.0180, -0.0017] | [-0.0186, -0.0010] | B better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | systematic | iso | top5 | -0.0185 | [-0.0357, -0.0033] | [-0.0334, -0.0040] | B better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | systematic | iso | rank_pct | +0.0080 | [+0.0007, +0.0158] | [+0.0010, +0.0153] | B better |
| q3b_bf16_mean | struct v2 (s1..s4) | a. q3b_bf16_mean vs letters_name | systematic | iso | nn_jaccard | -0.0207 | [-0.0334, -0.0086] | [-0.0305, -0.0111] | B better |
| q3b_bf16_mean | struct v2 (s1..s4) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | pom | top1 | +0.0551 | [+0.0393, +0.0707] | [+0.0428, +0.0677] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | pom | top5 | +0.0700 | [+0.0573, +0.0821] | [+0.0590, +0.0814] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | pom | rank_pct | -0.0075 | [-0.0094, -0.0057] | [-0.0092, -0.0058] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | pom | nn_jaccard | +0.0504 | [+0.0393, +0.0614] | [+0.0399, +0.0607] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | iso | top1 | +0.0060 | [+0.0003, +0.0118] | [+0.0010, +0.0116] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | iso | top5 | +0.0189 | [+0.0071, +0.0308] | [+0.0108, +0.0271] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | iso | rank_pct | -0.0094 | [-0.0135, -0.0057] | [-0.0123, -0.0066] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | iso | nn_jaccard | +0.0157 | [+0.0089, +0.0229] | [+0.0099, +0.0215] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | pom | top1 | +0.0335 | [+0.0199, +0.0482] | [+0.0216, +0.0455] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | pom | top5 | +0.0392 | [+0.0269, +0.0517] | [+0.0288, +0.0501] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | pom | rank_pct | -0.0057 | [-0.0075, -0.0040] | [-0.0074, -0.0043] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | pom | nn_jaccard | +0.0351 | [+0.0249, +0.0455] | [+0.0250, +0.0451] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | iso | top1 | +0.0025 | [-0.0028, +0.0075] | [-0.0025, +0.0076] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | iso | top5 | +0.0101 | [+0.0013, +0.0191] | [+0.0022, +0.0182] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | iso | rank_pct | -0.0088 | [-0.0120, -0.0059] | [-0.0115, -0.0061] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | iso | nn_jaccard | +0.0095 | [+0.0026, +0.0163] | [+0.0041, +0.0154] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | pom | top1 | +0.0214 | [+0.0040, +0.0371] | [+0.0077, +0.0348] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | pom | top5 | +0.0038 | [-0.0116, +0.0202] | [-0.0045, +0.0123] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | pom | rank_pct | -0.0005 | [-0.0012, +0.00004] | [-0.0007, -0.0003] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | pom | nn_jaccard | +0.0177 | [+0.0046, +0.0300] | [+0.0063, +0.0281] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | iso | top1 | +0.0083 | [+0.0023, +0.0148] | [+0.0020, +0.0149] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | iso | top5 | +0.0131 | [+0.0005, +0.0246] | [+0.0023, +0.0233] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | iso | rank_pct | -0.0023 | [-0.0048, -0.0001] | [-0.0047, +0.00002] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | iso | nn_jaccard | +0.0093 | [+0.0012, +0.0176] | [+0.0025, +0.0164] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | all | pom | top1 | +0.0187 | [+0.0008, +0.0381] | [+0.0059, +0.0317] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | all | pom | top5 | +0.0121 | [-0.0028, +0.0263] | [-0.0006, +0.0242] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | all | pom | rank_pct | -0.0033 | [-0.0054, -0.0013] | [-0.0052, -0.0013] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | all | pom | nn_jaccard | +0.0170 | [+0.0029, +0.0318] | [+0.0054, +0.0289] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | all | iso | top1 | -0.0038 | [-0.0128, +0.0053] | [-0.0101, +0.0028] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | all | iso | top5 | +0.0043 | [-0.0053, +0.0141] | [-0.0066, +0.0153] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | all | iso | rank_pct | -0.0023 | [-0.0079, +0.0030] | [-0.0075, +0.0029] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | all | iso | nn_jaccard | -0.0002 | [-0.0117, +0.0108] | [-0.0070, +0.0066] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | common | pom | top1 | +0.0157 | [-0.0106, +0.0420] | [-0.0122, +0.0429] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | common | pom | top5 | +0.0270 | [-0.0031, +0.0543] | [+0.0009, +0.0543] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | common | pom | rank_pct | -0.0112 | [-0.0189, -0.0046] | [-0.0170, -0.0057] | A better |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | common | pom | nn_jaccard | +0.0245 | [+0.0004, +0.0478] | [-0.0001, +0.0489] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | common | iso | top1 | -0.0040 | [-0.0210, +0.0124] | [-0.0164, +0.0088] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | common | iso | top5 | +0.0219 | [+0.0008, +0.0439] | [-0.0017, +0.0454] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | common | iso | rank_pct | -0.0085 | [-0.0204, +0.0055] | [-0.0208, +0.0033] | no reliable difference |
| q3b_bf16_mean | struct v2 (s1..s4) | h. q3b_bf16_mean vs base_A_mean | common | iso | nn_jaccard | +0.0162 | [-0.0056, +0.0390] | [+0.0006, +0.0315] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | all | pom | top1 | +0.0106 | [+0.0034, +0.0178] | [-0.0022, +0.0237] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | all | pom | top5 | +0.0082 | [-0.0009, +0.0171] | [-0.0101, +0.0262] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | all | pom | rank_pct | +0.0097 | [+0.0079, +0.0114] | [+0.0059, +0.0135] | B better |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | all | pom | nn_jaccard | +0.0099 | [+0.0030, +0.0170] | [-0.0019, +0.0218] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | all | iso | top1 | -0.0010 | [-0.0038, +0.0018] | [-0.0058, +0.0037] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | all | iso | top5 | +0.0036 | [-0.0019, +0.0087] | [-0.0068, +0.0133] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | all | iso | rank_pct | +0.0062 | [+0.0029, +0.0092] | [-0.0017, +0.0141] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | all | iso | nn_jaccard | -0.0068 | [-0.0113, -0.0024] | [-0.0143, +0.0004] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | common | pom | top1 | +0.0513 | [+0.0368, +0.0657] | [+0.0249, +0.0788] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | common | pom | top5 | +0.0733 | [+0.0535, +0.0933] | [+0.0390, +0.1089] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | common | pom | rank_pct | -0.0014 | [-0.0049, +0.0020] | [-0.0071, +0.0043] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | common | pom | nn_jaccard | +0.0497 | [+0.0353, +0.0637] | [+0.0282, +0.0735] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | common | iso | top1 | -0.0014 | [-0.0092, +0.0059] | [-0.0124, +0.0087] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | common | iso | top5 | +0.0108 | [-0.0010, +0.0218] | [-0.0102, +0.0317] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | common | iso | rank_pct | -0.0149 | [-0.0219, -0.0077] | [-0.0302, +0.0004] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | common | iso | nn_jaccard | -0.0059 | [-0.0167, +0.0049] | [-0.0225, +0.0109] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | systematic | pom | top1 | -0.0019 | [-0.0105, +0.0063] | [-0.0156, +0.0130] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | systematic | pom | top5 | -0.0118 | [-0.0220, -0.0015] | [-0.0323, +0.0093] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | systematic | pom | rank_pct | +0.0131 | [+0.0113, +0.0149] | [+0.0084, +0.0176] | B better |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | systematic | pom | nn_jaccard | -0.0022 | [-0.0104, +0.0059] | [-0.0159, +0.0120] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | systematic | iso | top1 | -0.0008 | [-0.0038, +0.0021] | [-0.0063, +0.0045] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | systematic | iso | top5 | +0.0014 | [-0.0044, +0.0074] | [-0.0102, +0.0132] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | systematic | iso | rank_pct | +0.0127 | [+0.0092, +0.0161] | [+0.0035, +0.0213] | B better |
| q3b_bf16_mean | namefam20 (s0..s19) | a. q3b_bf16_mean vs letters_name | systematic | iso | nn_jaccard | -0.0071 | [-0.0121, -0.0024] | [-0.0152, +0.0007] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | pom | top1 | +0.0389 | [+0.0336, +0.0448] | [+0.0304, +0.0470] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | pom | top5 | +0.0702 | [+0.0634, +0.0769] | [+0.0596, +0.0814] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | pom | rank_pct | -0.0120 | [-0.0131, -0.0108] | [-0.0140, -0.0101] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | pom | nn_jaccard | +0.0436 | [+0.0388, +0.0487] | [+0.0360, +0.0512] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | iso | top1 | +0.0032 | [+0.0009, +0.0057] | [+0.0006, +0.0059] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | iso | top5 | +0.0101 | [+0.0068, +0.0135] | [+0.0044, +0.0160] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | iso | rank_pct | -0.0100 | [-0.0115, -0.0085] | [-0.0126, -0.0072] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | d. letters_name+q3b_bf16_mean vs letters_name@named | all | iso | nn_jaccard | +0.0110 | [+0.0084, +0.0138] | [+0.0074, +0.0144] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | pom | top1 | +0.0290 | [+0.0242, +0.0340] | [+0.0201, +0.0380] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | pom | top5 | +0.0476 | [+0.0407, +0.0546] | [+0.0363, +0.0586] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | pom | rank_pct | -0.0107 | [-0.0118, -0.0096] | [-0.0129, -0.0085] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | pom | nn_jaccard | +0.0337 | [+0.0290, +0.0384] | [+0.0261, +0.0412] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | iso | top1 | -0.0001 | [-0.0024, +0.0022] | [-0.0032, +0.0034] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | iso | top5 | +0.0041 | [+0.0004, +0.0079] | [-0.0019, +0.0105] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | iso | rank_pct | -0.0099 | [-0.0116, -0.0083] | [-0.0132, -0.0067] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean | all | iso | nn_jaccard | +0.0082 | [+0.0052, +0.0113] | [+0.0042, +0.0120] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | pom | top1 | -0.0082 | [-0.0157, -0.0010] | [-0.0190, +0.0026] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | pom | top5 | -0.0002 | [-0.0061, +0.0057] | [-0.0111, +0.0111] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | pom | rank_pct | +0.0014 | [+0.0010, +0.0018] | [+0.0008, +0.0021] | B better |
| q3b_bf16_mean | namefam20 (s0..s19) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | pom | nn_jaccard | -0.0065 | [-0.0129, -0.0002] | [-0.0155, +0.0024] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | iso | top1 | +0.0008 | [-0.0020, +0.0035] | [-0.0039, +0.0055] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | iso | top5 | +0.0051 | [-0.0001, +0.0111] | [-0.0030, +0.0133] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | iso | rank_pct | +0.0057 | [+0.0040, +0.0073] | [+0.0028, +0.0088] | B better |
| q3b_bf16_mean | namefam20 (s0..s19) | g. chem_fp+q3b_bf16_mean vs chem_fp@named | all | iso | nn_jaccard | +0.0042 | [+0.0009, +0.0075] | [-0.0012, +0.0097] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | all | pom | top1 | +0.0120 | [+0.0058, +0.0183] | [+0.0018, +0.0222] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | all | pom | top5 | +0.0244 | [+0.0157, +0.0329] | [+0.0109, +0.0380] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | all | pom | rank_pct | -0.0040 | [-0.0056, -0.0023] | [-0.0069, -0.0013] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | all | pom | nn_jaccard | +0.0136 | [+0.0073, +0.0201] | [+0.0046, +0.0225] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | all | iso | top1 | -0.0018 | [-0.0043, +0.0007] | [-0.0066, +0.0032] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | all | iso | top5 | -0.0008 | [-0.0051, +0.0037] | [-0.0088, +0.0079] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | all | iso | rank_pct | -0.0076 | [-0.0101, -0.0050] | [-0.0135, -0.0014] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | all | iso | nn_jaccard | +0.0047 | [+0.0010, +0.0085] | [-0.0015, +0.0112] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | common | pom | top1 | +0.0231 | [+0.0097, +0.0359] | [+0.0005, +0.0440] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | common | pom | top5 | +0.0181 | [+0.0026, +0.0341] | [-0.0094, +0.0463] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | common | pom | rank_pct | -0.0083 | [-0.0121, -0.0046] | [-0.0155, -0.0021] | A better |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | common | pom | nn_jaccard | +0.0158 | [+0.0028, +0.0287] | [-0.0024, +0.0333] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | common | iso | top1 | -0.0036 | [-0.0106, +0.0033] | [-0.0158, +0.0074] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | common | iso | top5 | -0.0042 | [-0.0145, +0.0053] | [-0.0211, +0.0112] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | common | iso | rank_pct | -0.0013 | [-0.0073, +0.0043] | [-0.0140, +0.0113] | no reliable difference |
| q3b_bf16_mean | namefam20 (s0..s19) | h. q3b_bf16_mean vs base_A_mean | common | iso | nn_jaccard | +0.0094 | [-0.0016, +0.0206] | [-0.0072, +0.0262] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | all | pom | top1 | +0.0244 | [+0.0016, +0.0470] | [+0.0073, +0.0412] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | all | pom | top5 | +0.0013 | [-0.0171, +0.0194] | [-0.0161, +0.0176] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | all | pom | rank_pct | -0.0030 | [-0.0054, -0.0006] | [-0.0056, -0.0005] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | all | pom | nn_jaccard | +0.0198 | [-0.0022, +0.0421] | [+0.0043, +0.0345] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | all | iso | top1 | +0.0002 | [-0.0071, +0.0075] | [-0.0071, +0.0073] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | all | iso | top5 | +0.0043 | [-0.0063, +0.0155] | [-0.0070, +0.0154] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | all | iso | rank_pct | -0.0069 | [-0.0137, +0.0002] | [-0.0122, -0.0014] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | all | iso | nn_jaccard | +0.0048 | [-0.0030, +0.0128] | [-0.0034, +0.0129] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | common | pom | top1 | +0.0981 | [+0.0659, +0.1300] | [+0.0674, +0.1283] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | common | pom | top5 | +0.0980 | [+0.0584, +0.1360] | [+0.0627, +0.1311] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | common | pom | rank_pct | -0.0106 | [-0.0177, -0.0034] | [-0.0184, -0.0029] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | common | pom | nn_jaccard | +0.1009 | [+0.0638, +0.1376] | [+0.0739, +0.1277] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | common | iso | top1 | +0.0064 | [-0.0079, +0.0203] | [-0.0065, +0.0197] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | common | iso | top5 | +0.0167 | [-0.0135, +0.0454] | [-0.0058, +0.0400] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | common | iso | rank_pct | -0.0120 | [-0.0249, +0.0009] | [-0.0238, -0.0002] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | common | iso | nn_jaccard | +0.0306 | [+0.0128, +0.0493] | [+0.0138, +0.0476] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | systematic | pom | top1 | -0.0017 | [-0.0281, +0.0246] | [-0.0218, +0.0177] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | systematic | pom | top5 | -0.0332 | [-0.0536, -0.0123] | [-0.0524, -0.0140] | B better |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | systematic | pom | rank_pct | -0.0002 | [-0.0027, +0.0022] | [-0.0025, +0.0018] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | systematic | pom | nn_jaccard | -0.0088 | [-0.0316, +0.0146] | [-0.0266, +0.0080] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | systematic | iso | top1 | -0.0021 | [-0.0103, +0.0064] | [-0.0104, +0.0060] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | systematic | iso | top5 | -0.0008 | [-0.0139, +0.0122] | [-0.0129, +0.0112] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | systematic | iso | rank_pct | -0.0051 | [-0.0124, +0.0029] | [-0.0114, +0.0014] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | a. q7b_4bit_mean vs letters_name | systematic | iso | nn_jaccard | -0.0048 | [-0.0159, +0.0061] | [-0.0138, +0.0041] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | pom | top1 | +0.0752 | [+0.0601, +0.0906] | [+0.0626, +0.0874] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | pom | top5 | +0.0946 | [+0.0803, +0.1087] | [+0.0819, +0.1076] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | pom | rank_pct | -0.0101 | [-0.0125, -0.0079] | [-0.0121, -0.0084] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | pom | nn_jaccard | +0.0694 | [+0.0584, +0.0809] | [+0.0588, +0.0796] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | iso | top1 | +0.0058 | [-0.0002, +0.0121] | [+0.0009, +0.0107] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | iso | top5 | +0.0232 | [+0.0123, +0.0335] | [+0.0146, +0.0313] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | iso | rank_pct | -0.0138 | [-0.0171, -0.0102] | [-0.0171, -0.0105] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | iso | nn_jaccard | +0.0185 | [+0.0117, +0.0258] | [+0.0127, +0.0242] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | pom | top1 | +0.0227 | [+0.0063, +0.0390] | [+0.0092, +0.0362] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | pom | top5 | +0.0149 | [-0.0007, +0.0313] | [+0.0067, +0.0236] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | pom | rank_pct | -0.0006 | [-0.0012, -0.0002] | [-0.0008, -0.0004] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | pom | nn_jaccard | +0.0196 | [+0.0072, +0.0323] | [+0.0082, +0.0311] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | iso | top1 | +0.0053 | [-0.0005, +0.0115] | [-0.0012, +0.0116] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | iso | top5 | +0.0110 | [-0.0010, +0.0230] | [+0.0013, +0.0211] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | iso | rank_pct | -0.0042 | [-0.0070, -0.0014] | [-0.0067, -0.0018] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | iso | nn_jaccard | +0.0061 | [-0.0010, +0.0133] | [-0.0007, +0.0128] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | all | pom | top1 | +0.0234 | [+0.0073, +0.0407] | [+0.0091, +0.0380] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | all | pom | top5 | +0.0357 | [+0.0207, +0.0504] | [+0.0215, +0.0503] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | all | pom | rank_pct | -0.0064 | [-0.0085, -0.0045] | [-0.0087, -0.0042] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | all | pom | nn_jaccard | +0.0219 | [+0.0080, +0.0369] | [+0.0088, +0.0347] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | all | iso | top1 | +0.0030 | [-0.0043, +0.0103] | [-0.0035, +0.0095] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | all | iso | top5 | +0.0189 | [+0.0073, +0.0301] | [+0.0080, +0.0294] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | all | iso | rank_pct | -0.0136 | [-0.0180, -0.0093] | [-0.0188, -0.0087] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | all | iso | nn_jaccard | +0.0138 | [+0.0041, +0.0233] | [+0.0068, +0.0211] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | common | pom | top1 | +0.0279 | [-0.0086, +0.0647] | [-0.0008, +0.0567] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | common | pom | top5 | +0.0477 | [+0.0097, +0.0877] | [+0.0185, +0.0763] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | common | pom | rank_pct | -0.0159 | [-0.0250, -0.0080] | [-0.0228, -0.0093] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | common | pom | nn_jaccard | +0.0371 | [+0.0100, +0.0661] | [+0.0124, +0.0633] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | common | iso | top1 | -0.0007 | [-0.0146, +0.0129] | [-0.0134, +0.0125] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | common | iso | top5 | +0.0264 | [-0.0014, +0.0536] | [+0.0025, +0.0495] | no reliable difference |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | common | iso | rank_pct | -0.0153 | [-0.0255, -0.0049] | [-0.0262, -0.0049] | A better |
| q7b_4bit_mean | struct v2 (s1..s4) | h. q7b_4bit_mean vs base_A_mean | common | iso | nn_jaccard | +0.0243 | [+0.0063, +0.0417] | [+0.0072, +0.0415] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | all | pom | top1 | +0.0201 | [+0.0131, +0.0273] | [+0.0075, +0.0338] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | all | pom | top5 | +0.0296 | [+0.0209, +0.0379] | [+0.0108, +0.0500] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | all | pom | rank_pct | +0.0003 | [-0.0013, +0.0020] | [-0.0032, +0.0041] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | all | pom | nn_jaccard | +0.0157 | [+0.0093, +0.0225] | [+0.0041, +0.0280] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | all | iso | top1 | +0.0021 | [-0.0007, +0.0049] | [-0.0036, +0.0083] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | all | iso | top5 | +0.0070 | [+0.0022, +0.0120] | [-0.0028, +0.0173] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | all | iso | rank_pct | +0.0035 | [+0.0004, +0.0063] | [-0.0034, +0.0108] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | all | iso | nn_jaccard | +0.0004 | [-0.0032, +0.0045] | [-0.0070, +0.0077] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | common | pom | top1 | +0.0502 | [+0.0356, +0.0649] | [+0.0228, +0.0768] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | common | pom | top5 | +0.0817 | [+0.0635, +0.1008] | [+0.0408, +0.1189] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | common | pom | rank_pct | -0.0087 | [-0.0121, -0.0053] | [-0.0155, -0.0015] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | common | pom | nn_jaccard | +0.0500 | [+0.0355, +0.0644] | [+0.0277, +0.0732] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | common | iso | top1 | +0.0068 | [+0.0007, +0.0126] | [-0.0067, +0.0198] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | common | iso | top5 | +0.0290 | [+0.0174, +0.0406] | [+0.0086, +0.0497] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | common | iso | rank_pct | -0.0208 | [-0.0281, -0.0141] | [-0.0343, -0.0068] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | common | iso | nn_jaccard | +0.0135 | [+0.0036, +0.0241] | [-0.0016, +0.0294] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | systematic | pom | top1 | +0.0110 | [+0.0034, +0.0187] | [-0.0038, +0.0258] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | systematic | pom | top5 | +0.0137 | [+0.0045, +0.0232] | [-0.0099, +0.0355] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | systematic | pom | rank_pct | +0.0030 | [+0.0012, +0.0049] | [-0.0016, +0.0070] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | systematic | pom | nn_jaccard | +0.0053 | [-0.0016, +0.0124] | [-0.0086, +0.0189] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | systematic | iso | top1 | +0.0007 | [-0.0023, +0.0035] | [-0.0059, +0.0076] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | systematic | iso | top5 | +0.0003 | [-0.0059, +0.0063] | [-0.0117, +0.0120] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | systematic | iso | rank_pct | +0.0110 | [+0.0076, +0.0143] | [+0.0026, +0.0194] | B better |
| q7b_4bit_mean | namefam20 (s0..s19) | a. q7b_4bit_mean vs letters_name | systematic | iso | nn_jaccard | -0.0036 | [-0.0075, +0.0005] | [-0.0120, +0.0048] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | pom | top1 | +0.0490 | [+0.0440, +0.0543] | [+0.0400, +0.0580] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | pom | top5 | +0.0888 | [+0.0820, +0.0961] | [+0.0776, +0.1015] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | pom | rank_pct | -0.0173 | [-0.0186, -0.0161] | [-0.0199, -0.0150] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | pom | nn_jaccard | +0.0533 | [+0.0487, +0.0576] | [+0.0454, +0.0610] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | iso | top1 | +0.0024 | [+0.0002, +0.0045] | [-0.0009, +0.0060] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | iso | top5 | +0.0107 | [+0.0071, +0.0142] | [+0.0042, +0.0174] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | iso | rank_pct | -0.0138 | [-0.0157, -0.0119] | [-0.0170, -0.0105] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | d. letters_name+q7b_4bit_mean vs letters_name@named | all | iso | nn_jaccard | +0.0124 | [+0.0098, +0.0147] | [+0.0082, +0.0164] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | pom | top1 | -0.0014 | [-0.0080, +0.0051] | [-0.0130, +0.0101] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | pom | top5 | +0.0089 | [+0.0044, +0.0132] | [-0.0021, +0.0198] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | pom | rank_pct | +0.0006 | [+0.0002, +0.0011] | [+0.00002, +0.0013] | B better |
| q7b_4bit_mean | namefam20 (s0..s19) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | pom | nn_jaccard | -0.0012 | [-0.0068, +0.0046] | [-0.0110, +0.0084] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | iso | top1 | -0.0000 | [-0.0032, +0.0032] | [-0.0049, +0.0052] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | iso | top5 | +0.0070 | [+0.0019, +0.0128] | [-0.0003, +0.0147] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | iso | rank_pct | +0.0028 | [+0.0013, +0.0043] | [-0.00003, +0.0057] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | g. chem_fp+q7b_4bit_mean vs chem_fp@named | all | iso | nn_jaccard | +0.0036 | [+0.0002, +0.0072] | [-0.0016, +0.0090] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | all | pom | top1 | +0.0215 | [+0.0148, +0.0283] | [+0.0104, +0.0328] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | all | pom | top5 | +0.0458 | [+0.0370, +0.0546] | [+0.0303, +0.0618] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | all | pom | rank_pct | -0.0134 | [-0.0149, -0.0117] | [-0.0167, -0.0101] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | all | pom | nn_jaccard | +0.0193 | [+0.0130, +0.0257] | [+0.0098, +0.0291] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | all | iso | top1 | +0.0013 | [-0.0012, +0.0039] | [-0.0039, +0.0065] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | all | iso | top5 | +0.0027 | [-0.0016, +0.0071] | [-0.0062, +0.0124] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | all | iso | rank_pct | -0.0103 | [-0.0130, -0.0077] | [-0.0167, -0.0037] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | all | iso | nn_jaccard | +0.0119 | [+0.0081, +0.0160] | [+0.0054, +0.0186] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | common | pom | top1 | +0.0220 | [+0.0057, +0.0388] | [-0.0052, +0.0489] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | common | pom | top5 | +0.0265 | [+0.0094, +0.0445] | [-0.0076, +0.0590] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | common | pom | rank_pct | -0.0155 | [-0.0194, -0.0119] | [-0.0229, -0.0087] | A better |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | common | pom | nn_jaccard | +0.0160 | [+0.0019, +0.0296] | [-0.0067, +0.0390] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | common | iso | top1 | +0.0045 | [-0.0025, +0.0113] | [-0.0104, +0.0196] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | common | iso | top5 | +0.0140 | [+0.0029, +0.0251] | [-0.0064, +0.0330] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | common | iso | rank_pct | -0.0072 | [-0.0133, -0.0015] | [-0.0201, +0.0069] | no reliable difference |
| q7b_4bit_mean | namefam20 (s0..s19) | h. q7b_4bit_mean vs base_A_mean | common | iso | nn_jaccard | +0.0289 | [+0.0180, +0.0403] | [+0.0114, +0.0469] | A better |
| q14b_4bit_mean | pending (no per-query file) | | | | | | | | |

f skipped for q7b_4bit_mean: no random control in the registry.

## 2c. Agreement grid (descriptive)

Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons.

Each cell is the two-CI verdict for A minus B: + A better, - B better, 0 no reliable difference (rank_pct: lower is better, already accounted for in the symbol).

The pom top1 and top5 cells of the primary contrasts repeat section 0, which is authoritative and also carries the robustness verdict.

### struct v2 (s1..s4)

| row | pom top1 | pom top5 | pom rank_pct | pom nn_jaccard | iso top1 | iso top5 | iso rank_pct | iso nn_jaccard |
|---|---|---|---|---|---|---|---|---|
| q0p5b_mean: a. q0p5b_mean vs letters_name (all) | - | - | - | - | - | - | - | - |
| q0p5b_mean: a. q0p5b_mean vs letters_name (common) | + | 0 | - | 0 | 0 | - | - | 0 |
| q0p5b_mean: a. q0p5b_mean vs letters_name (systematic) | - | - | - | - | - | - | - | - |
| q0p5b_mean: d. letters_name+q0p5b_mean vs letters_name@named (all) | + | + | + | + | 0 | + | 0 | 0 |
| q0p5b_mean: f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean (all) | 0 | + | 0 | 0 | 0 | 0 | 0 | 0 |
| q0p5b_mean: g. chem_fp+q0p5b_mean vs chem_fp@named (all) | 0 | 0 | 0 | + | 0 | 0 | 0 | 0 |
| q0p5b_mean: h. q0p5b_mean vs base_A_mean (all) | - | - | - | - | 0 | - | - | - |
| q0p5b_mean: h. q0p5b_mean vs base_A_mean (common) | 0 | - | 0 | - | 0 | - | - | - |
| base_A_mean: a. base_A_mean vs letters_name (all) | 0 | - | - | 0 | 0 | - | 0 | 0 |
| base_A_mean: a. base_A_mean vs letters_name (common) | + | + | 0 | + | 0 | 0 | 0 | 0 |
| base_A_mean: a. base_A_mean vs letters_name (systematic) | - | - | - | - | 0 | - | 0 | - |
| base_A_mean: d. letters_name+base_A_mean vs letters_name@named (all) | + | + | + | + | 0 | + | + | + |
| base_A_mean: f. letters_name+base_A_mean vs letters_name+rand_A_mean (all) | + | + | + | + | 0 | 0 | + | + |
| base_A_mean: g. chem_fp+base_A_mean vs chem_fp@named (all) | 0 | 0 | + | 0 | 0 | 0 | 0 | 0 |
| q3b_bf16_mean: a. q3b_bf16_mean vs letters_name (all) | 0 | - | 0 | 0 | 0 | 0 | 0 | - |
| q3b_bf16_mean: a. q3b_bf16_mean vs letters_name (common) | + | + | 0 | + | 0 | 0 | 0 | + |
| q3b_bf16_mean: a. q3b_bf16_mean vs letters_name (systematic) | 0 | - | - | 0 | - | - | - | - |
| q3b_bf16_mean: d. letters_name+q3b_bf16_mean vs letters_name@named (all) | + | + | + | + | + | + | + | + |
| q3b_bf16_mean: f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean (all) | + | + | + | + | 0 | + | + | + |
| q3b_bf16_mean: g. chem_fp+q3b_bf16_mean vs chem_fp@named (all) | + | 0 | 0 | + | + | + | 0 | + |
| q3b_bf16_mean: h. q3b_bf16_mean vs base_A_mean (all) | + | 0 | + | + | 0 | 0 | 0 | 0 |
| q3b_bf16_mean: h. q3b_bf16_mean vs base_A_mean (common) | 0 | 0 | + | 0 | 0 | 0 | 0 | 0 |
| q7b_4bit_mean: a. q7b_4bit_mean vs letters_name (all) | + | 0 | + | 0 | 0 | 0 | 0 | 0 |
| q7b_4bit_mean: a. q7b_4bit_mean vs letters_name (common) | + | + | + | + | 0 | 0 | 0 | + |
| q7b_4bit_mean: a. q7b_4bit_mean vs letters_name (systematic) | 0 | - | 0 | 0 | 0 | 0 | 0 | 0 |
| q7b_4bit_mean: d. letters_name+q7b_4bit_mean vs letters_name@named (all) | + | + | + | + | 0 | + | + | + |
| q7b_4bit_mean: g. chem_fp+q7b_4bit_mean vs chem_fp@named (all) | + | 0 | + | + | 0 | 0 | + | 0 |
| q7b_4bit_mean: h. q7b_4bit_mean vs base_A_mean (all) | + | + | + | + | 0 | + | + | + |
| q7b_4bit_mean: h. q7b_4bit_mean vs base_A_mean (common) | 0 | + | + | + | 0 | 0 | + | + |
| q14b_4bit_mean: pending (no per-query file) | pending | pending | pending | pending | pending | pending | pending | pending |

### namefam20 (s0..s19)

| row | pom top1 | pom top5 | pom rank_pct | pom nn_jaccard | iso top1 | iso top5 | iso rank_pct | iso nn_jaccard |
|---|---|---|---|---|---|---|---|---|
| q0p5b_mean: a. q0p5b_mean vs letters_name (all) | - | - | - | - | 0 | 0 | - | - |
| q0p5b_mean: a. q0p5b_mean vs letters_name (common) | + | 0 | - | 0 | 0 | 0 | - | - |
| q0p5b_mean: a. q0p5b_mean vs letters_name (systematic) | - | - | - | - | 0 | 0 | - | - |
| q0p5b_mean: d. letters_name+q0p5b_mean vs letters_name@named (all) | + | + | + | + | 0 | 0 | 0 | 0 |
| q0p5b_mean: f. letters_name+q0p5b_mean vs letters_name+q0p5b_rand_mean (all) | + | + | + | + | 0 | 0 | 0 | 0 |
| q0p5b_mean: g. chem_fp+q0p5b_mean vs chem_fp@named (all) | - | 0 | - | 0 | 0 | 0 | - | 0 |
| q0p5b_mean: h. q0p5b_mean vs base_A_mean (all) | - | - | - | - | 0 | - | - | - |
| q0p5b_mean: h. q0p5b_mean vs base_A_mean (common) | 0 | 0 | - | - | 0 | - | - | - |
| base_A_mean: a. base_A_mean vs letters_name (all) | 0 | 0 | - | 0 | 0 | 0 | - | - |
| base_A_mean: a. base_A_mean vs letters_name (common) | + | + | 0 | + | 0 | 0 | + | 0 |
| base_A_mean: a. base_A_mean vs letters_name (systematic) | 0 | - | - | - | 0 | 0 | - | - |
| base_A_mean: d. letters_name+base_A_mean vs letters_name@named (all) | + | + | + | + | 0 | + | + | + |
| base_A_mean: f. letters_name+base_A_mean vs letters_name+rand_A_mean (all) | + | + | + | + | 0 | 0 | + | + |
| base_A_mean: g. chem_fp+base_A_mean vs chem_fp@named (all) | - | 0 | - | - | 0 | 0 | - | + |
| q3b_bf16_mean: a. q3b_bf16_mean vs letters_name (all) | 0 | 0 | - | 0 | 0 | 0 | 0 | 0 |
| q3b_bf16_mean: a. q3b_bf16_mean vs letters_name (common) | + | + | 0 | + | 0 | 0 | 0 | 0 |
| q3b_bf16_mean: a. q3b_bf16_mean vs letters_name (systematic) | 0 | 0 | - | 0 | 0 | 0 | - | 0 |
| q3b_bf16_mean: d. letters_name+q3b_bf16_mean vs letters_name@named (all) | + | + | + | + | + | + | + | + |
| q3b_bf16_mean: f. letters_name+q3b_bf16_mean vs letters_name+q3b_rand_bf16_mean (all) | + | + | + | + | 0 | 0 | + | + |
| q3b_bf16_mean: g. chem_fp+q3b_bf16_mean vs chem_fp@named (all) | 0 | 0 | - | 0 | 0 | 0 | - | 0 |
| q3b_bf16_mean: h. q3b_bf16_mean vs base_A_mean (all) | + | + | + | + | 0 | 0 | + | 0 |
| q3b_bf16_mean: h. q3b_bf16_mean vs base_A_mean (common) | + | 0 | + | 0 | 0 | 0 | 0 | 0 |
| q7b_4bit_mean: a. q7b_4bit_mean vs letters_name (all) | + | + | 0 | + | 0 | 0 | 0 | 0 |
| q7b_4bit_mean: a. q7b_4bit_mean vs letters_name (common) | + | + | + | + | 0 | + | + | 0 |
| q7b_4bit_mean: a. q7b_4bit_mean vs letters_name (systematic) | 0 | 0 | 0 | 0 | 0 | 0 | - | 0 |
| q7b_4bit_mean: d. letters_name+q7b_4bit_mean vs letters_name@named (all) | + | + | + | + | 0 | + | + | + |
| q7b_4bit_mean: g. chem_fp+q7b_4bit_mean vs chem_fp@named (all) | 0 | 0 | - | 0 | 0 | 0 | 0 | 0 |
| q7b_4bit_mean: h. q7b_4bit_mean vs base_A_mean (all) | + | + | + | + | 0 | 0 | + | + |
| q7b_4bit_mean: h. q7b_4bit_mean vs base_A_mean (common) | 0 | 0 | + | 0 | 0 | 0 | 0 | + |
| q14b_4bit_mean: pending (no per-query file) | pending | pending | pending | pending | pending | pending | pending | pending |

f skipped for q7b_4bit_mean: no random control in the registry.

## 3. Precision bridges

Recomputed from the per-query files through s2_compare (not parsed from s2_precision.md). A bridge is EQUIVALENT only if, for pom top1, pom top5 and iso nn_jaccard on both tables (struct s1..s4, namefam20 s0..s19), both the hierarchical and the molecule-cluster 95% CI of (candidate minus reference) lie inside [-0.02, +0.02]. Bridge 1 failing makes q3b_bf16_mean exploratory; bridge 2 or 3 failing makes every 4-bit model exploratory.

### Bridge 1: q1p5b_bf16_mean vs base_A_mean: EQUIVALENT

Worst absolute CI bound 0.0075.

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | -0.0020 | [-0.0075, +0.0033] | [-0.0054, +0.0013] | 1/4 |
| pom | top1 | namefam20 | -0.0015 | [-0.0030, -0.00005] | [-0.0026, -0.0002] | 3/20 |
| pom | top5 | struct | +0.0013 | [-0.0035, +0.0063] | [-0.0027, +0.0051] | 2/4 |
| pom | top5 | namefam20 | -0.0016 | [-0.0034, +0.0004] | [-0.0030, -0.00003] | 4/20 |
| iso | nn_jaccard | struct | -0.0004 | [-0.0030, +0.0023] | [-0.0024, +0.0014] | 1/4 |
| iso | nn_jaccard | namefam20 | +0.0006 | [-0.0003, +0.0015] | [-0.0002, +0.0014] | 12/20 |

#### Bridge 1, remaining metrics at the reference's layers (descriptive, not part of the verdict)

Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons.

Same layers and columns as the table above. No equivalence margin is applied to these rows (the +/-0.02 margin was set for pom top1, pom top5 and iso nn_jaccard only); they do not change the verdict. Mean is raw candidate minus reference; rank_pct: lower is better, so a negative mean favours the candidate. n_better counts splits where the candidate is better (lower for rank_pct).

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

### Bridge 2: q1p5b_4bit_mean vs base_A_mean: EQUIVALENT

Worst absolute CI bound 0.0174.

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | -0.0033 | [-0.0174, +0.0131] | [-0.0112, +0.0047] | 1/4 |
| pom | top1 | namefam20 | +0.0019 | [-0.0022, +0.0060] | [-0.0033, +0.0070] | 13/20 |
| pom | top5 | struct | +0.0005 | [-0.0078, +0.0091] | [-0.0078, +0.0090] | 2/4 |
| pom | top5 | namefam20 | +0.0024 | [-0.0029, +0.0080] | [-0.0040, +0.0089] | 8/20 |
| iso | nn_jaccard | struct | -0.0002 | [-0.0059, +0.0052] | [-0.0054, +0.0050] | 3/4 |
| iso | nn_jaccard | namefam20 | +0.0010 | [-0.0019, +0.0039] | [-0.0026, +0.0048] | 13/20 |

#### Bridge 2, remaining metrics at the reference's layers (descriptive, not part of the verdict)

Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons.

Same layers and columns as the table above. No equivalence margin is applied to these rows (the +/-0.02 margin was set for pom top1, pom top5 and iso nn_jaccard only); they do not change the verdict. Mean is raw candidate minus reference; rank_pct: lower is better, so a negative mean favours the candidate. n_better counts splits where the candidate is better (lower for rank_pct).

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

### Bridge 3: q3b_4bit_mean vs q3b_bf16_mean: EQUIVALENT

Worst absolute CI bound 0.0189.

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | -0.0068 | [-0.0189, +0.0045] | [-0.0158, +0.0024] | 1/4 |
| pom | top1 | namefam20 | +0.0017 | [-0.0029, +0.0061] | [-0.0036, +0.0069] | 12/20 |
| pom | top5 | struct | -0.0013 | [-0.0113, +0.0090] | [-0.0097, +0.0073] | 2/4 |
| pom | top5 | namefam20 | -0.0036 | [-0.0092, +0.0021] | [-0.0096, +0.0029] | 7/20 |
| iso | nn_jaccard | struct | +0.0030 | [-0.0041, +0.0094] | [-0.0018, +0.0080] | 3/4 |
| iso | nn_jaccard | namefam20 | -0.0021 | [-0.0050, +0.0011] | [-0.0059, +0.0015] | 6/20 |

#### Bridge 3, remaining metrics at the reference's layers (descriptive, not part of the verdict)

Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons.

Same layers and columns as the table above. No equivalence margin is applied to these rows (the +/-0.02 margin was set for pom top1, pom top5 and iso nn_jaccard only); they do not change the verdict. Mean is raw candidate minus reference; rank_pct: lower is better, so a negative mean favours the candidate. n_better counts splits where the candidate is better (lower for rank_pct).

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

Note on layer choice and precision: 4-bit quantization can shift the layer a model chooses on struct_s0 (q1p5b_4bit_mean chose pom 5 and iso 5 against base_A_mean pom 5 and iso 8; q3b_4bit_mean chose pom 16 and iso 10 against q3b_bf16_mean pom 10 and iso 14), so the 7B and 14B ladder rows use layers chosen by the 4-bit model itself, which the fixed-layer bridges above do not test; the 4-bit MLX activations are float16 (meta activation_dtype), not the float32 or bfloat16 of the HF runs. Each side at its own chosen layers is tabulated for information in s2_precision.md; it is not part of the verdict.
