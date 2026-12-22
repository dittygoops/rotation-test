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

## 1. Scaling table

Mean ± sd over the table's splits, wproc k=256, each model at its own struct_s0-chosen layers (layer, relative depth = layer / num_hidden_layers). Pom top1 and top5, iso nn_jaccard. Reference rows: letters_name (spelling) and chem_fp (structure). Rows with no per-query file yet are pending.

### struct v2 (s1..s4), all test names

| model | size | precision | pom layer (rel) | iso layer (rel) | pom top1 | pom top5 | iso nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 1 (0.04) | 21 (0.88) | 0.262 ± 0.017 | 0.572 ± 0.018 | 0.203 ± 0.008 |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 8 (0.29) | 0.285 ± 0.010 | 0.602 ± 0.015 | 0.221 ± 0.013 |
| q3b_bf16_mean | 3B | bf16 | 10 (0.28) | 14 (0.39) | 0.304 ± 0.026 | 0.614 ± 0.019 | 0.221 ± 0.010 |
| q7b_4bit_mean | 7B | 4-bit | 11 (0.39) | 7 (0.25) | 0.309 ± 0.022 | 0.638 ± 0.017 | 0.235 ± 0.008 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| letters_name | reference | n/a | n/a | n/a | 0.284 ± 0.004 | 0.637 ± 0.009 | 0.230 ± 0.006 |
| chem_fp | reference | n/a | n/a | n/a | 0.637 ± 0.026 | 0.922 ± 0.018 | 0.264 ± 0.011 |

### struct v2 (s1..s4), common test names

| model | size | precision | pom layer (rel) | iso layer (rel) | pom top1 | pom top5 | iso nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 1 (0.04) | 21 (0.88) | 0.239 ± 0.024 | 0.507 ± 0.027 | 0.224 ± 0.005 |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 8 (0.29) | 0.272 ± 0.025 | 0.546 ± 0.030 | 0.251 ± 0.013 |
| q3b_bf16_mean | 3B | bf16 | 10 (0.28) | 14 (0.39) | 0.288 ± 0.027 | 0.573 ± 0.025 | 0.267 ± 0.013 |
| q7b_4bit_mean | 7B | 4-bit | 11 (0.39) | 7 (0.25) | 0.300 ± 0.035 | 0.594 ± 0.032 | 0.275 ± 0.007 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| letters_name | reference | n/a | n/a | n/a | 0.202 ± 0.024 | 0.496 ± 0.010 | 0.245 ± 0.018 |
| chem_fp | reference | n/a | n/a | n/a | 0.643 ± 0.044 | 0.913 ± 0.023 | 0.296 ± 0.027 |

### namefam20 (s0..s19), all test names

| model | size | precision | pom layer (rel) | iso layer (rel) | pom top1 | pom top5 | iso nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 1 (0.04) | 21 (0.88) | 0.128 ± 0.011 | 0.331 ± 0.020 | 0.177 ± 0.007 |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 8 (0.29) | 0.140 ± 0.011 | 0.353 ± 0.022 | 0.201 ± 0.007 |
| q3b_bf16_mean | 3B | bf16 | 10 (0.28) | 14 (0.39) | 0.152 ± 0.010 | 0.377 ± 0.014 | 0.206 ± 0.007 |
| q7b_4bit_mean | 7B | 4-bit | 11 (0.39) | 7 (0.25) | 0.162 ± 0.012 | 0.399 ± 0.020 | 0.213 ± 0.007 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| letters_name | reference | n/a | n/a | n/a | 0.142 ± 0.009 | 0.369 ± 0.020 | 0.213 ± 0.008 |
| chem_fp | reference | n/a | n/a | n/a | 0.463 ± 0.017 | 0.789 ± 0.015 | 0.238 ± 0.010 |

### namefam20 (s0..s19), common test names

| model | size | precision | pom layer (rel) | iso layer (rel) | pom top1 | pom top5 | iso nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | 1 (0.04) | 21 (0.88) | 0.168 ± 0.026 | 0.391 ± 0.036 | 0.241 ± 0.023 |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 8 (0.29) | 0.167 ± 0.024 | 0.413 ± 0.034 | 0.302 ± 0.026 |
| q3b_bf16_mean | 3B | bf16 | 10 (0.28) | 14 (0.39) | 0.190 ± 0.025 | 0.431 ± 0.035 | 0.312 ± 0.021 |
| q7b_4bit_mean | 7B | 4-bit | 11 (0.39) | 7 (0.25) | 0.189 ± 0.025 | 0.440 ± 0.036 | 0.331 ± 0.023 |
| q14b_4bit_mean | 14B | 4-bit | pending | pending | pending | pending | pending |
| letters_name | reference | n/a | n/a | n/a | 0.139 ± 0.020 | 0.358 ± 0.034 | 0.317 ± 0.023 |
| chem_fp | reference | n/a | n/a | n/a | 0.531 ± 0.028 | 0.850 ± 0.014 | 0.306 ± 0.033 |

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

## 3. Precision bridges

Recomputed from the per-query files through s2_compare (not parsed from s2_precision.md). A bridge is EQUIVALENT only if, for pom top1, pom top5 and iso nn_jaccard on both tables (struct s1..s4, namefam20 s0..s19), both the hierarchical and the molecule-cluster 95% CI of (candidate minus reference) lie inside [-0.02, +0.02]. Bridge 1 failing makes q3b_bf16_mean exploratory; bridge 2 or 3 failing makes every 4-bit model exploratory.

### Bridge 1: q1p5b_bf16_mean vs base_A_mean: EQUIVALENT

Worst absolute CI bound 0.0075.

| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |
|---|---|---|---|---|---|---|
| pom | top1 | struct | -0.0020 | [-0.0075, +0.0033] | [-0.0054, +0.0013] | 1/4 |
| pom | top1 | namefam20 | -0.0015 | [-0.0030, -0.0000] | [-0.0026, -0.0002] | 3/20 |
| pom | top5 | struct | +0.0013 | [-0.0035, +0.0063] | [-0.0027, +0.0051] | 2/4 |
| pom | top5 | namefam20 | -0.0016 | [-0.0034, +0.0004] | [-0.0030, -0.0000] | 4/20 |
| iso | nn_jaccard | struct | -0.0004 | [-0.0030, +0.0023] | [-0.0024, +0.0014] | 1/4 |
| iso | nn_jaccard | namefam20 | +0.0006 | [-0.0003, +0.0015] | [-0.0002, +0.0014] | 12/20 |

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

Note on layer choice and precision: 4-bit quantization can shift the layer a model chooses on struct_s0 (q1p5b_4bit_mean chose pom 5 and iso 5 against base_A_mean pom 5 and iso 8; q3b_4bit_mean chose pom 16 and iso 10 against q3b_bf16_mean pom 10 and iso 14), so the 7B and 14B ladder rows use layers chosen by the 4-bit model itself, which the fixed-layer bridges above do not test; the 4-bit MLX activations are float16 (meta activation_dtype), not the float32 or bfloat16 of the HF runs. Each side at its own chosen layers is tabulated for information in s2_precision.md; it is not part of the verdict.
