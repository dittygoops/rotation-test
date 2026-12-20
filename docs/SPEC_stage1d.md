# Stage 1d spec: name-family + structure twin-free split

ROOT = the repository root. First read:
- `docs/SPEC_stage1c.md`
- `src/s0_splits.py` (the twin-free structure split: connected components at Tanimoto ≥ 0.7, `group_split`)
- `src/s1c_perquery.py`, `src/s1c_summarize.py`

Reuse the helpers by importing them. Don't copy-paste them.

Safety rules are as before:
- Run with `ROOT/.venv-llm/bin/python -I`.
- No network access and no installs.
- Only add new files. **Don't modify `data/processed/splits.parquet`** or any existing results or code. Write the new splits to `data/processed/splits_namefam.parquet` (index mol_id, one column per split).
- To evaluate, load the new columns into the in-memory `s1_eval.splits` DataFrame inside your new scripts (concatenate the columns after import). Don't change it on disk.
- No em dashes in any text you write.

## Why
Stage 1c found that Qwen's edge over letters-only on common names (POM target) survives on the common test names least similar to any train name. The strictly root-free subsets were too small, though (15-50 per split). Holding out whole name families makes every test name family-free by construction, which gives about 1,000 test molecules.

## Part 1: build the split (`src/s1d_splits.py`)
**Graph over the 4,963 named molecules.** Unnamed molecules are excluded from these splits. Add an edge when either holds:
- **Structure:** Tanimoto ≥ 0.7 (same fingerprints as s0_splits).
- **Name:** cosine ≥ τ between names in the letters-only TF-IDF space.
  - Use char_wb 1-4, the same settings as `letters_name`, L2-normalized and before SVD.
  - Fit the vectorizer on **all** names. Building a split may use inputs but never targets or labels.

**Choosing τ.** Before choosing, compute for τ in {0.4, 0.5, 0.6, 0.7}:
- the number of components
- the largest component's size and % of molecules
- the % of molecules in components of size 1

**Rule, fixed in advance:** choose the **lowest τ whose largest component is ≤ 10% of molecules** (≤ 496). If none qualifies, use 0.7 and report it.

Also report, for each τ, 5 example multi-member name families (up to 6 names each), sampled at random with seed 0.

**Split.** Use `group_split` with seeds 0-4, giving columns `namefam_s0`..`namefam_s4` with about 20% test. Values are "train" or "test", with NaN for unnamed molecules.

**Verify and report per seed:**
- the fraction of test molecules with structure Tanimoto ≥ 0.7 to any train molecule (must be 0)
- the fraction with a name cosine ≥ τ to any train name (must be 0)
- median max name cosine to train, and also on the struct splits for comparison
- n_test, and the fraction of common names in test vs. train

## Part 2: evaluate (`src/s1d_eval.py`, then `src/s1d_summarize.py` writes `results/s1d_summary.md`)
**Frozen protocol:**
- `wproc`, k=256.
- **Layers:** the published best layers in `results/s1b_best_layers.json`, chosen on struct_s0. **Don't re-pick layers on the new splits.**
- Write per-query rows in the same schema as `s1c_perquery.parquet` to `results/s1d_perquery.parquet`. Set `max_letters_cos` against train names of that namefam split.

**Feature sets:**
- rand_A, rand_A_mean, base_A, base_A_mean, inst_A, inst_A_mean
- letters_name, letters_iupac, minilm_name, base_IUPAC, chem_fp, base_ID
- the shuffled control for letters_name and base_A_mean

Both targets. chem_fp uses only the named molecules here, so the test sets are identical across rungs.

**ridge_concat** (same pipeline as s1b `run_added` / s1c): letters_name alone, letters_name+base_A_mean, letters_name+rand_A_mean, chem_fp alone, chem_fp+base_A_mean.

**Summary tables** (mean ± sd over namefam_s0..s4, with the struct-split mean from s1c alongside for comparison):
1. **Headline, both targets:** top1, top5, rank_pct, median rank, nn_jaccard, miss_overlap.
2. **Name type (common / systematic):** the same metrics.
   - Paired deltas base_A_mean minus letters_name and inst_A_mean minus letters_name, overall and on common and on systematic names.
   - Each gets a per-split bootstrap 95% CI (1,000 resamples, seed 0, the same scheme as s1c) and the number of splits above 0.
   - Metrics: top1, top5, rank_pct (negative is better for rank_pct, so state the sign convention), nn_jaccard.
3. **Added value:** combination minus base, with top1, top5, rank_pct and nn_jaccard deltas, per-split CIs and splits > 0. Also trained minus random (letters+base_A_mean vs. letters+rand_A_mean).

## Figure
`results/figs/fig_namefam.png` plus `.svg`, using the stage 1b style rules:
- Two panels: pom top-1 (left) and iso nn_jaccard (right).
- For each of rand_A_mean, letters_name, base_A_mean and chem_fp, show the struct-split mean and the namefam-split mean as two dots joined by a line (slope chart). Add across-split sd bars.

Look at the PNG after saving it and fix any overlaps.

## Report back
- The τ table and the chosen τ, with example families.
- The verification numbers per seed.
- Runtime.
- Every summary table, in full.
- Deviations, and anything that looks off.
