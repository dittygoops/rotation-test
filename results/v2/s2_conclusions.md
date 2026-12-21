# Stage 2 conclusions

Verdicts require two 95% percentile bootstrap intervals to exclude zero: a split-then-query bootstrap and a molecule-cluster bootstrap that resamples molecules shared across overlapping splits with fitted models held fixed. Intervals are per contrast, not adjusted for the number of contrasts, and conditional on this molecule set. On overlapping split sets (namefam20) cite only the verdict column. Ranks are conditional on each split's candidate set of test molecules.

Stage 2 scaling ladder: Qwen2.5 base models, mean-pooled name-span hidden states, frozen stage 1 retrieval protocol. Models without a per-query file are listed as pending; re-run `src/s2_report.py` once their files exist.

## 0. Primary family

Fixed before results. For each trained ladder model M, target pom, metrics top1 and top5, tables struct v2 (s1..s4) and namefam20: (a) M vs letters_name, common subset; (d) letters_name+M vs letters_name@named, all; (f) letters_name+M vs letters_name+rand(M), all, only where a random control exists; (h) M vs base_A_mean (1.5B fp32), all and common, for M other than base_A_mean. Every other contrast in this file is exploratory. The rule is the stage 1f rule (both CIs exclude 0 on the same side).

The robustness verdict applies the same rule with the struct_s0 test molecules removed from every split (both sides); it is n/a when no struct split file is supplied. Ranks are not recomputed after the removal.

A model is marked exploratory when its precision bridge is NOT EQUIVALENT or pending: q3b_bf16_mean if bridge 1 fails, every 4-bit model (7B, 14B) if bridge 2 or 3 fails (see section 3).

Verdicts require two 95% percentile bootstrap intervals to exclude zero: a split-then-query bootstrap and a molecule-cluster bootstrap that resamples molecules shared across overlapping splits with fitted models held fixed. Intervals are per contrast, not adjusted for the number of contrasts, and conditional on this molecule set. On overlapping split sets (namefam20) cite only the verdict column. Ranks are conditional on each split's candidate set of test molecules.

| model | table | contrast | subset | metric | mean | hier CI | cluster CI | verdict | robustness verdict |
|---|---|---|---|---|---|---|---|---|---|
| q0p5b_mean | pending (no per-query file) | | | | | | | | |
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
| q3b_bf16_mean | pending (no per-query file) | | | | | | | | |
| q7b_4bit_mean (exploratory) | pending (no per-query file) | | | | | | | | |
| q14b_4bit_mean (exploratory) | pending (no per-query file) | | | | | | | | |

## 1. Scaling table

Mean ± sd over the table's splits, wproc k=256, each model at its own struct_s0-chosen layers (layer, relative depth = layer / num_hidden_layers). Pom top1 and top5, iso nn_jaccard. Reference rows: letters_name (spelling) and chem_fp (structure). Rows with no per-query file yet are pending.

### struct v2 (s1..s4), all test names

| model | size | precision | pom layer (rel) | iso layer (rel) | pom top1 | pom top5 | iso nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | pending | pending | pending | pending | pending |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 8 (0.29) | 0.285 ± 0.010 | 0.602 ± 0.015 | 0.221 ± 0.013 |
| q3b_bf16_mean | 3B | bf16 | pending | pending | pending | pending | pending |
| q7b_4bit_mean (exploratory) | 7B | 4-bit | pending | pending | pending | pending | pending |
| q14b_4bit_mean (exploratory) | 14B | 4-bit | pending | pending | pending | pending | pending |
| letters_name | reference | n/a | n/a | n/a | 0.284 ± 0.004 | 0.637 ± 0.009 | 0.230 ± 0.006 |
| chem_fp | reference | n/a | n/a | n/a | 0.637 ± 0.026 | 0.922 ± 0.018 | 0.264 ± 0.011 |

### struct v2 (s1..s4), common test names

| model | size | precision | pom layer (rel) | iso layer (rel) | pom top1 | pom top5 | iso nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | pending | pending | pending | pending | pending |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 8 (0.29) | 0.272 ± 0.025 | 0.546 ± 0.030 | 0.251 ± 0.013 |
| q3b_bf16_mean | 3B | bf16 | pending | pending | pending | pending | pending |
| q7b_4bit_mean (exploratory) | 7B | 4-bit | pending | pending | pending | pending | pending |
| q14b_4bit_mean (exploratory) | 14B | 4-bit | pending | pending | pending | pending | pending |
| letters_name | reference | n/a | n/a | n/a | 0.202 ± 0.024 | 0.496 ± 0.010 | 0.245 ± 0.018 |
| chem_fp | reference | n/a | n/a | n/a | 0.643 ± 0.044 | 0.913 ± 0.023 | 0.296 ± 0.027 |

### namefam20 (s0..s19), all test names

| model | size | precision | pom layer (rel) | iso layer (rel) | pom top1 | pom top5 | iso nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | pending | pending | pending | pending | pending |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 8 (0.29) | 0.140 ± 0.011 | 0.353 ± 0.022 | 0.201 ± 0.007 |
| q3b_bf16_mean | 3B | bf16 | pending | pending | pending | pending | pending |
| q7b_4bit_mean (exploratory) | 7B | 4-bit | pending | pending | pending | pending | pending |
| q14b_4bit_mean (exploratory) | 14B | 4-bit | pending | pending | pending | pending | pending |
| letters_name | reference | n/a | n/a | n/a | 0.142 ± 0.009 | 0.369 ± 0.020 | 0.213 ± 0.008 |
| chem_fp | reference | n/a | n/a | n/a | 0.463 ± 0.017 | 0.789 ± 0.015 | 0.238 ± 0.010 |

### namefam20 (s0..s19), common test names

| model | size | precision | pom layer (rel) | iso layer (rel) | pom top1 | pom top5 | iso nn_jaccard |
|---|---|---|---|---|---|---|---|
| q0p5b_mean | 0.5B | fp32 | pending | pending | pending | pending | pending |
| base_A_mean | 1.5B | fp32 | 5 (0.18) | 8 (0.29) | 0.167 ± 0.024 | 0.413 ± 0.034 | 0.302 ± 0.026 |
| q3b_bf16_mean | 3B | bf16 | pending | pending | pending | pending | pending |
| q7b_4bit_mean (exploratory) | 7B | 4-bit | pending | pending | pending | pending | pending |
| q14b_4bit_mean (exploratory) | 14B | 4-bit | pending | pending | pending | pending | pending |
| letters_name | reference | n/a | n/a | n/a | 0.139 ± 0.020 | 0.358 ± 0.034 | 0.317 ± 0.023 |
| chem_fp | reference | n/a | n/a | n/a | 0.531 ± 0.028 | 0.850 ± 0.014 | 0.306 ± 0.033 |

## 2. Exploratory contrasts

Not part of the primary family. g: chem_fp+M vs chem_fp@named (all). a on all and systematic test names (the primary a is on common). Target pom; same rule, same tables.

| model | table | contrast | subset | metric | mean | hier CI | cluster CI | verdict |
|---|---|---|---|---|---|---|---|---|
| q0p5b_mean | pending (no per-query file) | | | | | | | |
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
| q3b_bf16_mean | pending (no per-query file) | | | | | | | |
| q7b_4bit_mean (exploratory) | pending (no per-query file) | | | | | | | |
| q14b_4bit_mean (exploratory) | pending (no per-query file) | | | | | | | |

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

### Bridge 2: q1p5b_4bit_mean vs base_A_mean: pending

Pending: the candidate or reference per-query file is missing.

### Bridge 3: q3b_4bit_mean vs q3b_bf16_mean: pending

Pending: the candidate or reference per-query file is missing.
