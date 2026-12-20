# Stage 1b spec: whitened rotation, added-value tests, better metrics

ROOT = the repository root. Read `docs/SPEC_stage1.md` and the stage 1 code (`src/common_s1.py`, `src/s1_eval.py`, `src/s1_procrustes.py`, `src/s1_extract.py`) first, and reuse their helpers (import them; don't copy-paste). The same safety rules apply: scripts in `ROOT/src/`, run with `ROOT/.venv-llm/bin/python -I`, `HF_HOME=ROOT/data/hf_cache`, only the already-downloaded pinned models (load from the local snapshot, no network), `use_safetensors=True`, `trust_remote_code=False`, and no other network access. Don't modify or delete `results/s1_results.csv` or any stage 1 feature file.

## Why this stage exists
Stage 1 used plain Procrustes on raw PCA components. Qwen hidden states have a few rogue or massive dimensions (Timkey & van Schijndel 2021; Sun et al. 2024). These dominate the PCA variance, so the rotation spends itself on them.

A quick check on struct_s0 (POM, k=256, top1) showed this:

| feature set | plain | whitened |
|---|---|---|
| base_A L8 | 0.053 | 0.245 |
| rand_A L1 | 0.12 | 0.21 |
| letters_name | 0.248 | 0.293 |
| minilm_name | 0.137 | 0.246 |

Whitened means dividing each train-fit PC by its train std. Whitening uses no target information, and the only target-supervised step is still one rotation plus one scale. Whitening Y as well made things worse, so don't whiten Y.

## Part A: whitened Procrustes ("wproc"), new primary protocol

**Method.** For each feature set, layer and split:
1. Center X on the train mean, then fit PCA-k on train (as in stage 1).
2. Whitening: divide each PC by its train std, plus 1e-8.
3. Center Y on the train mean.
4. Fit Procrustes with scale (the existing `procrustes_fit`). Predict on test.

**Settings.**
- k values: pom {64, 128, 256, 512}, iso {32, 64, 256}. Primary k = 256 for both targets.
- You can reuse the stage 1 shared-PCA trick: fit PCA once at the max k, then take the leading columns. Whiten each truncation with its own column stds, which is the same thing.

**What to run.**
- Every layer of every LLM run, all feature sets, and all 8 splits (struct_s0..s4, cluster_s0, murcko_s0, random_s0). For murcko, random and cluster, only the best layer and the k sweep are needed.
- Shuffled control for wproc at k=256 and k=512 on the struct splits, for every non-LLM feature set and for each LLM run at its best layer.

**Best layer.** Choose it per run and per target on struct_s0 only, by wproc top1 at k=256 for pom and by `nn_jaccard` at k=256 for iso (defined in Part B). Record the choice in a small JSON (`results/s1b_best_layers.json`).

## Part B: metrics (add to all retrieval rows, plain and wproc)
- `top1`, `top5`, `dim_r`: as before.
- `rank_pct`: mean over test queries of (rank - 1) / (n_test - 1). 0 is perfect and 0.5 is chance. Ties are half-ranks, as in stage 1.
- `nn_jaccard`: for each test query, the Jaccard similarity between its true 138-label set and the label set of the top-1 retrieved test molecule (excluding nothing; if the top-1 is itself, Jaccard is that of itself, which is 1). Report the mean.
  - Also log `nn_jaccard_chance`: the mean Jaccard over 20,000 random ordered pairs of distinct test molecules, seed 0.
  - Also log `nn_jaccard_oracle`: the mean over test queries of the best Jaccard to any other test molecule.
  - This fixes the iso floor problem: many molecules have identical label sets, so exact top-1 identity is often impossible there. Report `nn_jaccard` for the pom target too.
- Also recompute the plain Procrustes rows with the new metrics at the stage 1 primary k (pom 256, iso 32), so plain vs whitened can be compared on every metric. Write these as method `procrustes` rows in the new CSV.

## Part C: mean-pooled name-token features (new extraction)
Runs `base_A_mean`, `inst_A_mean`, `rand_A_mean`:
- Same models and prompt as base_A, inst_A and rand_A (`The smell of {prompt_name} is`, seed 0 for the random model).
- Instead of the last token, average the hidden states over the tokens that cover `{prompt_name}`. Find that span with the tokenizer's `return_offsets_mapping=True`. A token belongs to the span if its character range overlaps the name's character range.
- Save float16 (n, 29, 1536) plus mol_ids, as in stage 1. Log 5 examples of token spans (the tokens and the decoded span) for a human check.
- Layer 0 is no longer constant here, which is fine.

## Part D: added-value tests (the key question)
**Question:** do the LLM's states carry smell-map information beyond what the spelling of the name gives (letters_name), and beyond chemical structure (chem_fp)?

**Blocks.** Each block is that feature set's train-fit PCA-256, whitened (as in Part A). Concatenate blocks column-wise. Fit ridge regression from the concatenation, with alpha picked on a 10% inner validation slice of train, as in the stage 1 probe, from logspace(-1, 5, 7).

**Feature combinations.** Each LLM block uses its run's struct_s0 best layer for pom.

| base | added block |
|---|---|
| `letters_name` | `base_A`, `base_A_mean`, `inst_A`, `rand_A` (control: same string through a random network), `rand_A_mean`, `minilm_name` |
| `chem_fp` | `base_A`, `base_A_mean`, `letters_name`, `minilm_name` |

Also fit each base alone, through the same block and ridge pipeline.

**Outputs, for each combination and each struct split, on the intersection of molecules that have both blocks:**
1. Ridge to pom: `top1`, `rank_pct`, `nn_jaccard`, `dim_r` on test.
2. Ridge to iso: `rank_pct`, `nn_jaccard`, `dim_r`.
3. Label probe (multi-output ridge to the 138 labels, the same probe recipe as stage 1 but on the concatenated blocks): `auroc138` and `auroc_lf113`.
4. Paired deltas (combination minus base alone, same molecules, same split).
   - Per split: a paired bootstrap 95% CI over test molecules, 1,000 resamples, seed 0. Do this for top1, nn_jaccard and auroc138. For AUROC, use a vectorized rank-based AUROC and resample molecules, recomputing macro AUROC over the labels that still have at least one positive and one negative.
   - Across splits: mean ± sd, and the number of splits (out of 5) where the delta is above 0.

Method names in the CSV: `ridge_concat` (pom and iso rows) and `probe_concat`. feature_set names look like `letters_name+base_A`.

## Part E: name-type subgroups
For wproc k=256 on the struct splits, for base_A, base_A_mean, inst_A, rand_A, letters_name, minilm_name and chem_fp:
- `top1_common` and `top1_systematic`: rank among all test molecules, as in stage 1.
- `nn_jaccard_common` and `nn_jaccard_systematic`.
- For the Part D combinations `letters_name+base_A` and `letters_name+base_A_mean`: the auroc138 delta, computed on common-name test molecules only and on systematic-name test molecules only.
  - The probe is still trained on all train molecules.
  - Use labels with at least 5 positives within that test subgroup.
  - Include the per-split bootstrap CI.

## Output
- `results/s1b_results.csv`: same long format and resumable keying as `s1_results.csv`, including the plain-Procrustes recomputation rows.
- Extra metric names are allowed, plus a `ci_lo` and a `ci_hi` column, NaN where they don't apply.

## Part F: summary and figures (`src/s1b_summarize.py`)
`results/s1b_summary.md`. Use mean ± sd over the 5 struct splits, and best layers chosen on struct_s0 only.

1. **Headline table (wproc, k=256).**
   - **Rows:**
     - shuffled control
     - rand_A, rand_A_mean
     - letters_name, letters_iupac
     - base_ID
     - minilm_name, minilm_A
     - chem_fp
     - base_A, base_A_mean, inst_A, inst_A_mean
     - base_B, base_IUPAC, inst_IUPAC
   - **Columns:**
     - pom: top1, top5, rank_pct, nn_jaccard, dim_r
     - iso: rank_pct, nn_jaccard, dim_r
     - best layer for each target
   - Put the nn_jaccard chance and oracle values in a footer line.
2. **Plain vs whitened, every rung.** Use top1 (pom) and nn_jaccard (iso) at each protocol's own best layer.
3. **Added-value table (Part D).** Each base alone, each combination, and each delta with its mean ± sd, splits > 0 and per-split CIs.
4. **Name-type table (Part E).**
5. **k sweep (wproc).** For base_A, base_A_mean, letters_name, minilm_name and chem_fp.
6. **Split comparison (wproc, best layer).** For base_A, base_A_mean, letters_name and chem_fp: struct (mean) vs cluster_s0 vs murcko_s0 vs random_s0.

**Figures** (same style rules as stage 1: palette, direct labels in #191919, gray dashed references, no top or right spines, PNG at 200 dpi plus SVG):
- `fig_layers_wproc_pom.png`: top1 vs relative depth.
  - **Lines:** base_A, base_A_mean, inst_A and rand_A.
  - **References:** letters_name, minilm_name, chem_fp and shuffled.
  - **base_A_mean color:** a darker step of the base blue, dashed. Check that it's distinguishable.
- `fig_layers_wproc_iso.png`: nn_jaccard vs depth, with the chance and oracle reference lines.
- `fig_added_value.png`: a horizontal dot-and-CI plot, one row per combination. x is the delta in auroc138 (left panel) and the delta in pom top1 (right panel), with a zero line. Mean across splits with an across-split sd bar.
- `fig_plain_vs_whitened.png`: a slope chart, plain to whitened top1 (pom) per rung.
- Look at each PNG after saving it and fix overlaps.

## Runtime
Estimate before running everything:
- The extraction is about 9 minutes per run, so about 30 minutes for the three.
- The eval is probably under an hour.
- If the total estimate is over 3 hours, run struct_s0 completely first and report its timing.

## Report back
- What was run, the runtime table, and any NaNs or skipped rows.
- Deviations and why.
- The headline, added-value and name-type tables pasted in full.
- Five token-span examples.
- Anything that looks off.
