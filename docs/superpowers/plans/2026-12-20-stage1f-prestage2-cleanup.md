# Stage 1f (pre-stage-2 cleanup) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the open items from the stage 1e code review, settle the name-family (namefam) result with 20 stable splits and a confidence-interval-based conclusion rule, and freeze the protocol before stage 2.

**Architecture:** Small hardening edits to `src/common_s1.py` and the summarizers. A stable group split and 20 namefam seeds in `src/s1d_splits.py`. A new statistics module `src/s1f_stats.py` (hierarchical paired bootstrap on per-query tables). A new report script `src/s1f_report.py`. Then the stage 1b/1c/1d evaluation is rerun into `results/v2/` (features are NOT re-extracted), with the stage 1e outputs archived first.

**Tech Stack:** Python 3.12 in `ROOT/.venv-llm`, numpy, pandas, scikit-learn, scipy, rdkit. Tests are plain-assert scripts run directly (the project has no pytest; follow `src/test_s1e.py`).

**Spec:** `docs/SPEC_stage1e.md` (the protocol being hardened) plus the stage 1e review findings, quoted in each task below. Frozen protocol: `docs/PROTOCOL_v2.md`.

## Global Constraints
- ROOT = the repository root. Run Python as `ROOT/.venv-llm/bin/python -I` with `HF_HOME=ROOT/data/hf_cache`. No network, no installs.
- Never write into v1 locations: `data/features/`, `data/processed/`, `results/` outside `results/v2/`. `src_v1/` is never edited.
- Do NOT re-extract features. `data/features_v2/` stays as is. Prompt names (`prompt_name`) must not change; any task that rebuilds `processed_v2/molecules.parquet` asserts `prompt_name` is identical to the archived copy.
- Struct splits (`data/processed/splits.parquet`) are never rebuilt or changed.
- No em dashes in any text, code comment or report.
- Git: the repo is local (`git init` done, baseline commit `f9adcd0`). Commit after each task with a message ending in:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_01MpBxL4A4cN8a6RmABh8D5T`.
  Data, logs, parquet, npy, png, svg and results csv are git-ignored; that is intended.
- Tests run as `cd ROOT && .venv-llm/bin/python -I src/<test>.py`; a test file prints `ALL ... PASSED` and exits non-zero on any failure.

## Review Focus
1. **A stale or partial input silently used.** A missing `processed_v2/splits_namefam20.parquet`, a missing s1c/s1d part file, or a resumed `s1b_results.csv` from before this stage must raise, not fall back. Tests are in Tasks 1 and 6.
2. **Unpaired deltas.** A bootstrap delta between two configs whose per-split query sets differ (different mol_ids, e.g. `base_IUPAC` has fewer molecules) must raise, not silently intersect. Test in Task 4.
3. **rank_pct sign.** Lower rank_pct is better. Every "A better" verdict must use the flipped sign for rank_pct. Test in Task 4.
4. **Changed name type leaking into prompts.** The leading-qualifier rule changes only `name_type`, never `prompt_name`. The assert is in Task 2; the run check is in Task 6.
5. **Stable split still sensitive to small edits.** Merging two groups must leave the other groups' assignments essentially unchanged (test-set Jaccard ≥ 0.9). Test in Task 3.

---

### Task 1: Hardening (versioning, missing inputs, report hygiene)

Review findings addressed: `pread` falls back silently (Important 4); `RT_VERSION=v1` can write into v1 (Important 5); s1c `assemble` skips missing parts (Minor 8); flag double count, hard-coded "13", stale "5 struct splits" text (Minor 5, 6, 7); untested `ms5`/`cnt5`/`guard_write`/`pread`; `name_type` duplicated from stage 0 (Minor 11).

**Files:**
- Modify: `src/common_s1.py` (VERSION handling lines 13-24, `guard_write` 30-38, `pread` 41-44)
- Modify: `src/s1c_perquery.py:118-125` (`assemble`), the same pattern in `src/s1d_eval.py` assemble
- Modify: `src/s1e_compare.py` (lines ~115, ~216), `src/s1b_summarize.py:1,94`, `src/s1c_summarize.py:2`
- Create: `src/test_s1f.py`

**Interfaces:**
- Produces: `REQUIRE_V2: frozenset[str]` in `common_s1`, containing `"molecules.parquet"`, `"splits_namefam.parquet"` and `"splits_namefam20.parquet"`. `pread(name) -> str` raises `FileNotFoundError` when `name in REQUIRE_V2` and the v2 copy is missing.
- Produces: `guard_write(path) -> str` raises `RuntimeError` for any v1 location, whatever the version. `RT_VERSION` other than `v2` raises at import with the message "v1 is reproduced by src_v1/, not by RT_VERSION=v1".
- Produces: `src/test_s1f.py`, which later tasks append to.

- [ ] **Step 1: Write failing tests in `src/test_s1f.py`**
  - `test_guard_write`: `guard_write(f"{ROOT}/results/x.md")`, `.../data/features/a.npy` and `.../data/processed/a.parquet` raise `RuntimeError`; `.../results/v2/x.md` returns the path.
  - `test_pread_strict`: point `common_s1.PROC` at an empty temp dir (monkeypatch the module attribute). `pread("splits_namefam20.parquet")` raises `FileNotFoundError`; `pread("splits.parquet")` returns `f"{PROC_V1}/splits.parquet"`.
  - `test_ms5_cnt5`: `ms5([9, 1, 2, 3, 4])` starts with `"2.500 ± 1.291 [5-split 3.800]"`; `ms5([1, 2, 3])` == `"2.000 ± 1.000"`; `cnt5([-1, 1, 1, -1, 1])` == `"3/4 (3/5)"`; `cnt5(np.array([1, -1, -1, -1, -1]), better=lambda x: x < 0)` == `"4/4 (4/5)"`.
  - `test_name_type_parity`: on every named molecule of `processed_v2/molecules.parquet`, `common_s1.name_type(raw name)` equals the stored `name_type_v1` (the stage 0 type). This pins the duplicated rule to stage 0.
- [ ] **Step 2:** Run `src/test_s1f.py`. Expected: FAIL in `test_pread_strict` (pread falls back today); the other tests may already pass and pin current behavior.
- [ ] **Step 3:** Implement the `common_s1` changes above. In both `assemble` functions, assert that every expected part file exists before concatenating, naming the missing ones. In `s1e_compare.py`: compute the name-type change count from the molecules table; stop section 7 from appending to `FLAGS` (add a `record: bool = True` parameter to `headline`). Fix the stale "5 struct splits" text so it says the primary is s1..s4.
- [ ] **Step 4:** Run `src/test_s1f.py`, `src/test_s1e.py`, `src/test_s1b_auroc.py`, `src/s1_procrustes.py`. Expected: all PASS.
- [ ] **Step 5:** Commit: "stage 1f task 1: strict v2 reads, v1 write guard, report hygiene".

### Task 2: Name type ignores leading stereo qualifiers

Review finding (Minor 3): 27 names with a leading stereo qualifier, such as `(+)-menthone`, `(e)-beta-ocimene` and `(-)-alpha-copaene`, are tagged "systematic" only because of the parentheses. Meanwhile `carvone, (+-)-` (trailing, stripped) is "common". The fix changes the name type only. The prompt the models see is unchanged.

**Files:**
- Modify: `src/common_s1.py` (add `strip_leading_stereo`, add `name_type_v2f`)
- Modify: `src/s1e_names.py` (store `name_type` from the new function; keep the previous value as `name_type_1e`; assert prompt names are unchanged against the archived table; log every type change)
- Test: `src/test_s1f.py`

**Interfaces:**
- Produces: `strip_leading_stereo(s: str) -> str`. It repeatedly removes a leading `(...)-` or `(...)` group (one level of parentheses, hyphen optional) whose content passes the existing `is_stereo_only`, and returns the rest stripped.
- Produces: `name_type_v2f(prompt_name) -> "common" | "systematic" | None` = `name_type(strip_leading_stereo(prompt_name))`. Column `name_type` in `processed_v2/molecules.parquet` uses it from now on.

- [ ] **Step 1: Failing tests** (`test_leading_stereo`):
  - common: `(+)-menthone`, `(e)-beta-ocimene`, `(-)-alpha-copaene`, `(1r,2s)-menthol`, `(+-)-cashmeran`
  - systematic: `(2-methylpropyl)-benzene` (content not stereo), `(e)-2-hexenal` (digit remains), `ethyl (e)-2-butenoate`
  - unchanged by stripping: `vanillin` stays `vanillin`
  - kept tails (documented under-stripping, test that `clean_prompt_name` leaves them): `4-methyl-2-phenyl-2-pentenal, (e)+(z)` and a nested-parenthesis tail `x, (1s-(1alpha,3aalpha))-`
- [ ] **Step 2:** Run. Expected: FAIL (function not defined).
- [ ] **Step 3:** Implement. In `s1e_names.py`, archive handling is done in Task 6. Here, add `assert (new.prompt_name.fillna("") == old.prompt_name.fillna("")).all()` against `data/processed_v2/archive_1e/molecules.parquet` when that file exists, and record the type-change count in `name_cleaning_report.json` as `n_type_changes_leading_stereo`.
- [ ] **Step 4:** Run all test files. Expected: PASS.
- [ ] **Step 5:** Commit: "stage 1f task 2: name type ignores leading stereo qualifiers".

### Task 3: Stable group split and 20 namefam seeds

Review finding (Important 1): 11 name edits changed the namefam component count (1666 to 1669). `RandomState(seed).permutation(n_groups)` then redrew the whole split (v1/v2 test overlap 65-69%), so the v1-vs-v2 namefam deltas mixed the fixes with a new test sample. Sorting groups before permuting does not fix this, because the permutation still depends on the group count. Instead, give each molecule a fixed random number and order groups by their members' minimum.

**Files:**
- Modify: `src/s1d_splits.py` (add `group_split_stable`; build `namefam20_s0..s19`; keep writing the existing 5 columns `namefam_s0..s4` unchanged with the old `group_split`, for the record)
- Test: `src/test_s1f.py`

**Interfaces:**
- Produces: `group_split_stable(labels: np.ndarray, seed: int, N: int) -> np.ndarray[bool]`.
  - `u = np.random.RandomState(seed).random_sample(N)`; group priority = `min(u[members])`; groups are visited in ascending priority.
  - Same greedy fill as `group_split`: stop when the test count reaches `0.20*N`; skip a group that would push test above `0.22*N`.
- Produces: `processed_v2/splits_namefam20.parquet`: index `mol_id` over all 4,983 molecules, columns `namefam20_s0..namefam20_s19`, values "train"/"test", NaN for unnamed. Same graph and same tau rule as now (expected tau 0.7 by fallback).
- Produces: `results/v2/s1d_splits20_report.json`, with per seed: n_test, leak checks, fraction common in test/train; plus mean pairwise test-set Jaccard across the 20 seeds, and the stability check below.

- [ ] **Step 1: Failing tests** (`test_group_split_stable`). Use synthetic labels: N=5000, group sizes drawn from a geometric distribution (rng seed 0), plus one group of 1,900.
  - Deterministic for a fixed seed.
  - Test fraction is between 0.19 and 0.221.
  - Every group is entirely train or entirely test.
  - The 1,900 group is always train (it exceeds the cap).
  - **Stability:** merge two random small groups into one. For seeds 0..19, the mean test-set Jaccard between before and after is ≥ 0.9. The same check with the old `group_split` is printed for contrast, not asserted.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Real-data stability check for the report: also build the stable splits from the v1 prompt names graph (column `prompt_name_v1`, same rule), and report the per-seed test-set Jaccard between the v1-name and v2-name versions. It is expected high, because only 11 names differ.
- [ ] **Step 4:** Run tests, then `src/s1d_splits.py`. Expected: 0 leaks for all 25 columns; the report is written.
- [ ] **Step 5:** Commit: "stage 1f task 3: stable group split, 20 namefam seeds".

### Task 4: Hierarchical paired bootstrap module

Review finding (Important 2): the stage 1e conclusion rule (mean sign plus 3 of 4 splits) has no magnitude or CI criterion, so near-zero contrasts flip. Replace it with a CI for the mean-over-splits paired delta.

**Files:**
- Create: `src/s1f_stats.py`
- Test: `src/test_s1f.py`

**Interfaces:**
- Produces: `perq_values(df: pd.DataFrame, metric: str) -> np.ndarray`, per query, for one (config, split) frame. The definitions match `s1c_summarize`:
  - `top1` = `rank <= 1`
  - `top5` = `rank <= 5`
  - `rank_pct` = `(rank - 1) / (n_test - 1)`, where `n_test` = number of rows of that config and split before any subset selection
  - `nn_jaccard` = `jac_nn`
- Produces: `paired_delta(pa: pd.DataFrame, pb: pd.DataFrame, metric: str, splits: list[str], subset: str | None = None, B: int = 2000, seed: int = 0) -> dict`.
  - `pa`/`pb`: per-query rows for config A and config B (columns as in `s1c_perquery.parquet`).
  - `subset` filters on `name_type` after computing per-query values.
  - Returns keys `mean, lo, hi, lo_mol, hi_mol, n_better, n_splits, verdict`.
    - `mean` = mean over splits of the per-split mean delta (A minus B).
    - `lo, hi`: 2.5/97.5 percentiles of the hierarchical bootstrap. Each draw resamples splits with replacement, then resamples paired query deltas within each drawn split, and averages.
    - `lo_mol, hi_mol`: splits fixed, queries resampled.
    - `n_better` counts splits where A is better.
    - `verdict` is `"A better"` if the CI of the A-is-better delta is entirely above 0, `"B better"` if entirely below, else `"no reliable difference"`. For `rank_pct`, "A better" means delta < 0: compute on the negated delta.
  - Raises `ValueError` if, in any split, A and B do not have identical mol_id sets.
- [ ] **Step 1: Failing tests** (`test_paired_delta`, synthetic frames, 4 splits × 300 queries):
  - A rank = B rank − 1 where B rank > 1 (A better): top1 verdict `"A better"`, rank_pct verdict `"A better"`, rank_pct `mean < 0`.
  - A identical to B: `mean == 0`, verdict `"no reliable difference"`.
  - Pure noise with mean zero (independent ranks drawn from the same distribution, seed 1): verdict `"no reliable difference"`.
  - One mol_id dropped from A in one split: `ValueError`.
  - `lo <= lo_mol` is not required, but `lo <= mean <= hi` holds.
  - **Reproduction against real data:** for `base_A_mean` and `letters_name` wproc k=256 pom on struct_s0..s4, the per-split mean of `perq_values(..., "top1")` equals the `top1` value in `results/v2/s1b_results.csv` (wproc, control none, best layer) to 1e-9.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement, vectorised (B×n index draws with `np.random.default_rng(seed)`).
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: "stage 1f task 4: hierarchical paired bootstrap".

### Task 5: Namefam-20 evaluation and conclusions report

**Files:**
- Modify: `src/s1d_eval.py`
  - Add `--splitset {namefam, namefam20, namefam_v1}`, default `namefam`.
  - It selects the split file and columns: `namefam` = `processed_v2/splits_namefam.parquet` namefam_s0..s4; `namefam20` = `processed_v2/splits_namefam20.parquet`; `namefam_v1` = the v1 file `data/processed/splits_namefam.parquet` (read only).
  - Outputs: `results/v2/s1d_perquery.parquet`, `results/v2/s1d20_perquery.parquet` and `results/v2/s1d_v1splits_perquery.parquet`, with separate part directories.
  - `max_letters_cos` is computed against each split's own train names, as now.
- Create: `src/s1f_report.py`, which writes `results/v2/s1f_conclusions.md`.

**Interfaces:**
- Consumes: `paired_delta`, `perq_values` (Task 4); the per-query tables (struct: `results/v2/s1c_perquery.parquet`; v1: `results/s1c_perquery.parquet`, `results/s1d_perquery.parquet`); the best layers in `results/v2/s1b_best_layers.json`.
  - For LLM rows, select `layer == BEST[fs][f"wproc_{target}"]`.
  - For ridge_concat, use k=512 for combinations and k=256 for `@named` bases, matching `s1d_summarize.rk`.
- `s1f_conclusions.md` contents:
  1. **Headline per split set:** mean ± sd of top1, top5, rank_pct and nn_jaccard per feature set, both targets, for all/common/systematic test names. Split sets: struct s1..s4, namefam20 s0..s19, namefam s1..s4, namefam_v1 s1..s4.
  2. **Contrast table:** one row per contrast × target × subset. Columns: split set, metric, mean, hierarchical CI, molecule-only CI, n_better/n_splits, verdict. Metrics: top1, top5, rank_pct, nn_jaccard. Contrasts (A minus B):
     - a. `base_A_mean` vs `letters_name` (all, common, systematic)
     - b. `inst_A_mean` vs `letters_name` (all, common)
     - c. `base_A_mean` vs `rand_A_mean` (all)
     - d. `letters_name+base_A_mean` vs `letters_name` (struct: base row `letters_name@named`; same on namefam)
     - e. `letters_name+rand_A_mean` vs `letters_name@named`
     - f. `letters_name+base_A_mean` vs `letters_name+rand_A_mean`
     - g. `chem_fp+base_A_mean` vs `chem_fp@named`
  3. **v1 vs v2 under the CI rule:** for each contrast on struct s1..s4 and namefam s1..s4, the v1 and v2 verdicts side by side, with CHANGED marked. Then two lines that separate the causes on namefam:
     - "fix effect" = v2 code on v1 splits vs v1
     - "redraw effect" = v2 code on v2 splits vs v2 code on v1 splits
  4. **Split overlap facts:**
     - v1/v2 namefam test-set Jaccard per seed
     - struct_s1..s4 test overlap with struct_s0 test (fraction of each split's test also in struct_s0 test)
     - mean pairwise Jaccard of the 20 namefam20 test sets
- [ ] **Step 1: Failing test** (`test_report_smoke`): run `s1f_report.build(tables)` on a tiny synthetic per-query table set (2 feature sets, 2 splits). It returns a markdown string containing the headers `## 1.`, `## 2.`, `## 3.`, `## 4.` and the verdict strings. Expose `build(tables: dict[str, pd.DataFrame], best: dict) -> str` and keep file I/O in `main()`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement both files.
- [ ] **Step 4:** Run the tests. Expected: PASS. (The real run happens in Task 6.)
- [ ] **Step 5:** Commit: "stage 1f task 5: namefam20/v1-split eval modes and CI conclusions report".

### Task 6: Rerun, letters-SVD check, protocol update

**Files:**
- Create: `src/s1f_letters_svd_check.py`, which writes `results/v2/s1f_letters_svd_check.md`
- Modify: `docs/PROTOCOL_v2.md`, `src/s1e_compare.py` (section 6 rule replaced by a pointer to `s1f_conclusions.md` section 3; section 5 states the namefam v1/v2 test overlap)

- [ ] **Step 1: Archive** (shell copy, not through `guard_write`):
  - `results/v2/` → `results/v2/archive_1e/` (all files except the archive dir itself)
  - `data/processed_v2/{molecules,splits_namefam}.parquet` → `data/processed_v2/archive_1e/`
  - Then delete `results/v2/s1b_results.csv` and `results/v2/s1b_results_done_units.txt`, and the part dirs under `data/cache/v2/`, so nothing resumes. Verify with `ls` that they are gone.
- [ ] **Step 2: Rebuild names and splits:** run `src/s1e_names.py`. Expected: the prompt_name assert passes; about 27 type changes are logged. Then run `src/s1d_splits.py` and assert the rebuilt `namefam_s0..s4` columns equal `archive_1e/splits_namefam.parquet`.
- [ ] **Step 3: Rerun the evaluation:**
  - `src/s1b_eval.py` (all parts, as in stage 1e)
  - `src/s1c_perquery.py --splits struct_s0,...,struct_s4` and `--assemble`
  - `src/s1d_eval.py` for each `--splitset` (`namefam`, `namefam20`, `namefam_v1`), then `--assemble`
  - the summarizers `s1b/s1c/s1d_summarize.py`, `s1e_compare.py`, `s1f_report.py`

  Expected:
  - The s1c reproduction check passes.
  - Shuffled controls are about chance.
  - Every wproc headline cell in `s1b_results.csv` for configs that do not use `name_type` is identical to `archive_1e/s1b_results.csv` (they must not move; assert and report the max abs diff).
- [ ] **Step 4: Letters SVD check.** For `letters_name` and `letters_iupac`, on struct_s0..s4, both targets, wproc k=256, compute top1, top5, rank_pct and nn_jaccard with `TruncatedSVD(512, random_state=0)` (current, randomized) vs `algorithm="arpack"`. Write a table and the max abs diff. The protocol keeps the randomized SVD (deterministic, documented) and states the measured difference.
- [ ] **Step 5: `PROTOCOL_v2.md` additions:**
  - **C:** namefam20 is the primary namefam set (stable split, seeds 0-19, all 20 reported); namefam_s0..s4 are kept for the record.
  - **H:** the reporting rule is now the hierarchical CI verdict; state the struct_s1..s4 overlap with struct_s0 test.
  - **A:** the name type uses `strip_leading_stereo`. Known kept tails (nested parentheses, `(e)+(z)`). Two names whose stripped trailing qualifier carried a locant (`nonadienyl acetate, (2e,6z)-`, `pentamethylheptenone, (3z)-`) are left as stripped, a documented limitation.
  - **D:** features are stored as float16. Stage 2 must assert no inf/NaN after the cast and log the max |value| per layer.
  - **D:** the letters SVD sensitivity number.
- [ ] **Step 6: Verification.** Run all test files, then list:
  - the `s1f_conclusions.md` section 2 rows for contrasts a (common, pom top1/top5/rank_pct) and d, f, g on struct and namefam20
  - the section 3 v1-vs-v2 verdict table
  - runtime
- [ ] **Step 7:** Commit: "stage 1f task 6: rerun, letters SVD check, protocol update".

### Task 7: Molecule-cluster bootstrap (plan defect found after Task 6)

The Task 6 results expose a defect in Task 4's design. The 20 namefam20 test sets overlap heavily (mean pairwise Jaccard 0.478; 769 unique common-name molecules across 20 seeds of about 270 each). The hierarchical bootstrap treats each seed's queries as independent draws, so on namefam20 its CI is about 1.7-1.9x too narrow. The controller's check with a molecule-cluster bootstrap (reference script `/private/tmp/claude-501/s/223095374198/scratchpad/clus/clus.py`) gives, for `base_A_mean` vs `letters_name`, pom, common, top1 on namefam20: +0.0282 [+0.0049, +0.0533], against the hierarchical [+0.0137, +0.0421]. The independent sampling unit is the molecule.

**Files:**
- Modify: `src/s1f_stats.py` (add the cluster CI to `paired_delta`; the verdict uses both CIs)
- Modify: `src/s1f_report.py` (show the cluster CI column; the verdict text follows the new rule; state the rule in the report header)
- Modify: `docs/PROTOCOL_v2.md` section H (state the rule)
- Test: `src/test_s1f.py`

**Interfaces:**
- `paired_delta(...)` keeps its signature. It adds return keys `lo_clu, hi_clu`.
  - Cluster bootstrap: pool the paired per-query deltas of all requested splits (after the subset filter). Each draw gives every unique mol_id a multinomial weight (n_unique draws, equal probability, `np.random.default_rng(seed)`, B draws). The estimate is the mean over splits of each split's weighted mean delta. A split whose weights sum to 0 in a draw is skipped in that draw's mean (nanmean).
  - `verdict` is "A better" / "B better" only if BOTH the hierarchical CI (`lo, hi`) and the cluster CI (`lo_clu, hi_clu`) exclude 0 on the same side (with the rank_pct sign flip). Otherwise it is "no reliable difference".
- [ ] **Step 1: Failing tests:**
  - (a) Fully overlapping splits: 20 splits with the same 300 mol_ids and identical deltas in every split. Cluster CI width > 3 × hierarchical CI width.
  - (b) Disjoint splits (each mol_id in one split only): the cluster and molecule-only CIs agree within 25% in width.
  - (c) Verdict needs both: a frame set where the hierarchical CI excludes 0 but the cluster CI does not gives "no reliable difference".
  - (d) Real-data reference: on `results/v2/s1d20_perquery.parquet`, `base_A_mean` (pom best layer) vs `letters_name`, pom, common, top1, all 20 seeds: `mean` = +0.0282 ± 0.0001 and the cluster CI is within ±0.004 of [+0.0049, +0.0533].
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement (vectorised, like the existing hierarchical code). Regenerate `results/v2/s1f_conclusions.md` with `src/s1f_report.py` (no evaluation rerun). Update PROTOCOL H.
- [ ] **Step 4:** Run all test files. Expected: PASS. List the section 3 verdict changes vs the Task 6 version of `s1f_conclusions.md` (keep a copy as `/private/tmp/claude-501/s/223095374198/scratchpad/t7/s1f_conclusions_task6.md` before regenerating).
- [ ] **Step 5:** Commit: "stage 1f task 7: molecule-cluster bootstrap for overlapping splits".
