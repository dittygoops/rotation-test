# Stage 1c spec: per-query results, top-5 everywhere, overlap on misses, root-free common names

ROOT = the repository root. First read:
- `docs/SPEC_stage1b.md`
- `src/s1b_eval.py`, `src/s1_eval.py`, `src/common_s1.py`, `src/s1_baselines.py`

Reuse their helpers by importing them: `pca_scores`, `whiten`, `procrustes_fit`, `jaccard_info`, `retrieval`, `block_Z`, `ridge_alpha_fit`, `build_fs`, `compute_best_layers`, the name-type column, and the letters-only TF-IDF recipe. Don't copy-paste them.

Safety rules are as before:
- Scripts go in `ROOT/src/`. Run them with `ROOT/.venv-llm/bin/python -I`.
- No network access and no downloads.
- Don't modify or delete any existing results, features or code. Only add new files.

## Why
The user wants top-5 reported alongside top-1 everywhere, and two follow-ups:
- **"Overlap on misses":** label Jaccard between the true molecule and the top-1 retrieved molecule, averaged only over queries where top-1 is wrong.
- **The root-free common-name test:** is Qwen's common-name edge over letters-only on POM just name families (for example "vanillin" in test while "ethyl vanillate" is in train)?

## Part 1: per-query table (the foundation)
New script `src/s1c_perquery.py`. It writes `results/s1c_perquery.parquet` (CSV if parquet isn't available), with one row per (config, test molecule).

**Columns:**
- `feature_set, run, layer, target, split, k, method`
- `mol_id, name_type`
- `rank` (half-rank of the true molecule, exactly as `retrieval_metrics`), `top1_id` (the retrieved test molecule, same tie-breaking as `retrieval_metrics`), `jac_nn` (Jaccard of the true vs. retrieved label sets)
- `jac_top5_mean` (mean Jaccard between the true molecule and the 5 nearest retrieved test molecules, own molecule included if retrieved)
- `max_letters_cos` (see Part 3)

**Configs.** All use struct_s0..s4 and both targets, at the published best layers from `results/s1b_best_layers.json` for the matching target.
1. `wproc`, k=256, for every feature set in the s1b headline table.
2. `wproc`, k=512 (pom only), for base_A_mean, inst_A_mean, letters_name, chem_fp, rand_A_mean.
3. `ridge_concat` pom and iso for every Part D combination and each base alone (`letters_name@named`, `chem_fp@named`), same pipeline as `run_added`.

**Reproduction check (required).** Aggregate your per-query table to `top1`, `top5` and `nn_jaccard`, then compare with `results/s1b_results.csv` for the same configs. They must match to 1e-9. Report the maximum absolute difference. If anything mismatches, stop and report rather than continuing.

## Part 2: metrics from the per-query table
New script `src/s1c_summarize.py`, writing `results/s1c_summary.md`. Report mean ± sd over the 5 struct splits, plus the number of splits where a delta is above 0. Paired deltas also get a per-split bootstrap 95% CI over test molecules (1,000 resamples, seed 0, reuse `boot_delta`).

1. **Headline (wproc k=256), both targets.**
   - Columns: top1, top5, nn_jaccard, `miss_overlap` (mean `jac_nn` over queries with rank > 1), `top5_overlap` (mean `jac_top5_mean`), and n_miss.
2. **Name type (wproc k=256, pom and iso).** Every headline rung, with top1/top5/nn_jaccard/miss_overlap computed separately on common and systematic names (ranking is among all test molecules, as before). Then the paired delta of base_A_mean minus letters_name and inst_A_mean minus letters_name on the common and the systematic subsets: top1, top5, nn_jaccard and miss_overlap, with per-split CIs and the count of splits above 0.
3. **Added value (ridge_concat), top5 and miss_overlap deltas.** Same layout as the s1b added-value table, overall and by name type.
4. **k=512 version of table 2** for base_A_mean vs. letters_name on pom.

## Part 3: root-free common names
**Similarity to train names.** For each test molecule, compute `max_letters_cos`: the maximum cosine similarity between its name and any **train** molecule's name in the letters-only TF-IDF space.
- Use the exact letters_name recipe (char_wb 1-4 TF-IDF), fit on train names of that split, before SVD. Use the raw TF-IDF vectors, L2-normalized.
- TF-IDF already down-weights generic chunks such as "ethyl".

**Root-free subsets of the common test names, per split:**
- **(a) Primary:** common test names with `max_letters_cos` below the median of `max_letters_cos` over that split's common test names, split into the "low" and "high" halves.
- **(b) Strict substring rule:** a common test name is root-free if none of its within-word lowercase letter 5-grams appears in any train name. Ignore "generic" 5-grams, meaning those occurring in more than 1% of all molecule names (count each name once). Also report the variant with 6-grams.
- Report n per subset per split. Log 10 examples of excluded and 10 of included common test names (with their most similar train name) for the human check.

**For each subset** (low half, high half, strict-5, strict-6), with base_A_mean, inst_A_mean, letters_name, minilm_name, rand_A_mean and chem_fp (wproc k=256, both targets, published layers):
- top1, top5, nn_jaccard and miss_overlap
- the paired deltas base_A_mean minus letters_name and inst_A_mean minus letters_name, with per-split CIs and splits > 0

If a subset has fewer than 30 molecules in a split, still report it, but flag it.

**Sanity check to report:** letters_name top1 on the high half should exceed the low half. If it doesn't, the similarity measure isn't capturing the leak, so say so.

## Figures
One figure, `figs/fig_rootfree.png` plus `.svg`, using the stage 1b style rules (palette, direct labels in #191919, no top or right spines, 200 dpi):
- Two panels: pom top5 (left) and iso nn_jaccard (right).
- The x-axis groups are common-low, common-high, systematic.
- Dots with across-split sd bars for base_A_mean, letters_name and chem_fp.

Look at the PNG after saving it and fix any overlaps.

## Report back
- Runtime.
- The reproduction-check max difference.
- Every table in `s1c_summary.md`, pasted in full.
- Subset sizes, and the example names.
- The sanity-check result.
- Any deviations, and anything that looks off.
