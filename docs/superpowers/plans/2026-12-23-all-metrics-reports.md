# All-Metrics Reports Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every generated conclusions report shows all four retrieval metrics (top1, top5, rank_pct, nn_jaccard) for both targets (pom, iso), plus an agreement grid that shows at a glance where the metrics agree or disagree, without touching the pre-registered verdict sections.

**Architecture:** One shared helper `agreement_grid` lives in `src/s1f_report.py` (s2_report already imports from it). `src/s2_report.py` gains a target parameter on its contrast pairing, an all-metric scaling table, a combination (ridge_concat) table, an all-metric descriptive contrast section, and the grid. `src/s1f_report.py` gains the grid only (its sections 1 and 2 already carry all metrics and both targets).

**Tech Stack:** Python 3, numpy, pandas; tests are plain scripts (no pytest). Run with `.venv-llm/bin/python -I`.

**Spec:** User instruction, 2026-12-23: "we cannot rely simply on top1 metric only. all of these metrics have to be shared and understood. your conclusions as well that you're drawing need to be holistic". Controller ruling (approved by the user): the extra metrics are added as DESCRIPTIVE results; the pre-registered primary family (top1, top5, pom) and its verdicts stay exactly as they are.

## Global Constraints

- Metrics: exactly `("top1", "top5", "rank_pct", "nn_jaccard")` (`s1f_stats.METRICS`); targets exactly `("pom", "iso")`.
- rank_pct: lower is better. `paired_delta` already flips the sign for the verdict; the reported mean stays raw A minus B (negative favours A). Every new table that shows rank_pct says "rank_pct: lower is better".
- Verdict rule unchanged: `s1f_stats.paired_delta` defaults (B=2000, seed 0), both hier and cluster CI exclude 0 on the same side.
- Pre-registered sections are frozen: s2 section 0 and section 3, s1f section 0, must be byte-identical to the current committed output (except section-0 gets ONE added pointer sentence in s2, at its end).
- Every new section header says "descriptive" and carries this sentence verbatim: "Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons."
- No em dashes (U+2014) anywhere: code, comments, md, commit messages. s2_report.main already asserts this for its output; add the same assert in s1f_report.main.
- Only numbers computed from the per-query files; no hand-typed result numbers.
- Commits end with:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01MpBxL4A4cN8a6RmABh8D5T`
- No absolute personal paths in committed files.

## Review Focus

- A model whose per-query file is missing (the 14B) must render as `pending` in every new table and the grid, never crash and never `n/a`.
- A contrast with no random control (7B, 14B for f) must be omitted from the grid row set with the same "f skipped" note style, not shown as a blank cell.
- rank_pct direction in the grid: A with LOWER rank_pct must show `+` (A better), never `-`.
- The iso ridge_concat frames exist in the stage 2 per-query files; contrasts d, f, g on iso must use them (not the pom frames).
- Regenerating must leave every existing number in s2 sections 0 and 3 and s1f sections 0 to 4 unchanged.

---

### Task 1: Agreement grid helper and s1f grid section

**Files:**
- Modify: `src/s1f_report.py` (add `agreement_grid`, `_symbol`, new section `_section5` appended in `build`, em-dash assert in `main`)
- Test: `src/test_s1f.py`

**Interfaces:**
- Produces: `agreement_grid(rows: dict, row_keys: list, label: callable) -> list[str]` where `rows` maps `(row_key, tg, metric)` to a `paired_delta` result dict or None, `row_keys` is the ordered list of row keys, `label(row_key) -> str`. Returns markdown lines of one table with columns `| row | pom top1 | pom top5 | pom rank_pct | pom nn_jaccard | iso top1 | iso top5 | iso rank_pct | iso nn_jaccard |`. Cell symbol from `_symbol(r)`: `+` for verdict "A better", `-` for "B better", `0` for "no reliable difference", `pending` for None. Also `_symbol(r: dict | None) -> str`.
- Produces: the legend line (verbatim): "Each cell is the two-CI verdict for A minus B: + A better, - B better, 0 no reliable difference (rank_pct: lower is better, already accounted for in the symbol)."

- [ ] **Step 1: Write the failing tests** in `src/test_s1f.py`:

```python
def test_symbol():
    assert s1f_report._symbol(None) == "pending"
    assert s1f_report._symbol({"verdict": "A better"}) == "+"
    assert s1f_report._symbol({"verdict": "B better"}) == "-"
    assert s1f_report._symbol({"verdict": "no reliable difference"}) == "0"

def test_agreement_grid_shape_and_rank_direction():
    # synthetic: A has rank 1 everywhere, B has rank 50, so A better on top1 and on rank_pct
    rows = {}
    for tg in ("pom", "iso"):
        for m in ("top1", "top5", "rank_pct", "nn_jaccard"):
            rows[("x", tg, m)] = {"verdict": "A better"}
    L = s1f_report.agreement_grid(rows, ["x"], lambda k: "a. A vs B")
    assert L[0].count("|") == 10 and "pom rank_pct" in L[0] and "iso nn_jaccard" in L[0]
    assert L[2] == "| a. A vs B | + | + | + | + | + | + | + | + |"
```

Also add a real-data direction test that builds two tiny per-query frames (2 splits x 30 molecules, `rank` column, `jac_nn`, `name_type`, `mol_id`, `split`) where A's ranks are all 1 and B's all 20, calls `s1f_stats.paired_delta(pa, pb, "rank_pct", splits)` and asserts `s1f_report._symbol(r) == "+"`.

- [ ] **Step 2: Run** `.venv-llm/bin/python -I src/test_s1f.py`; expected: AttributeError on `_symbol`.
- [ ] **Step 3: Implement** `_symbol`, `agreement_grid` in `src/s1f_report.py`, and `_section5(tabs, res)` titled `## 5. Agreement grid (descriptive)` with the verbatim descriptive sentence and legend, one grid per table key, rows = every (contrast, subset) in `CONTRASTS` order, using the `res` dict `build` already computes (`res[(key, cid, tg, sn, m)]`). Append `_section5` after `_section4` in `build`. Add `assert chr(0x2014) not in text` before writing in `main`.
- [ ] **Step 4: Run** all of `.venv-llm/bin/python -I src/test_s1f.py`; expected `ALL STAGE 1F TESTS PASSED`.
- [ ] **Step 5: Regenerate** `results/v2/s1f_conclusions.md` with `.venv-llm/bin/python -I src/s1f_report.py` (check its docstring/argparse for required inputs). Verify with `git diff --stat` and `git diff results/v2/s1f_conclusions.md | grep '^-' | grep -v '^---'` printing nothing (only additions). If the script cannot find an input file, STOP and report BLOCKED; do not change inputs.
- [ ] **Step 6: Commit** `src/s1f_report.py src/test_s1f.py results/v2/s1f_conclusions.md` with message "s1f report: agreement grid across all metrics and both targets".

### Task 2: Stage 2 report, all metrics and both targets

**Files:**
- Modify: `src/s2_report.py`
- Test: `src/test_s2.py`

**Interfaces:**
- Consumes: `s1f_report.agreement_grid`, `s1f_report._symbol` (Task 1); `s1f_stats.METRICS`.
- Produces: `_pair(frames, cid, M, runs, tg="pom")` (tg selects the target for every frame it returns; default keeps current behaviour); `_mean_sd(frames, run, fs, tg, metric, splits, sub, method="wproc")` (method `"ridge_concat"` does not filter k); `DESCRIPTIVE = [("a", ("all", "common", "systematic")), ("d", ("all",)), ("f", ("all",)), ("g", ("all",)), ("h", ("all", "common"))]`.

New report layout (sections 0 and 3 unchanged apart from one pointer sentence at the end of section 0: "Section 2b and the agreement grid in section 2c show every contrast on all four metrics and both targets."):
- Section 1 (replaces the current scaling table): per table x subset (all, common), TWO tables, one per target, columns `| model | size | precision | layer (rel) | top1 | top5 | rank_pct | nn_jaccard |`. Rows: the ladder models, then the random controls registered as some ladder model's `rand` (in ladder order), then `letters_name` and `chem_fp` as references. Random-control rows are labelled `{run} (random weights)`. The pom table shows the pom layer, the iso table the iso layer. Header sentence keeps the existing wording and adds "rank_pct: lower is better."
- Section 1b `### Combinations (ridge_concat)`: per table x target, subset all, columns `| feature set | top1 | top5 | rank_pct | nn_jaccard |`, rows: `letters_name@named`, then for each ladder model M present `letters_name+M` and, when M has a rand, `letters_name+rand(M)`; then `chem_fp@named` and `chem_fp+M` per M. Header sentence: "Ridge on concatenated train-fit PCA blocks; compare only within this table (the ridge pipeline scores letters_name lower than wproc does)."
- Section 2 (existing exploratory pom top1/top5) stays as is.
- Section 2b `## 2b. All-metric contrasts (descriptive)`: for every ladder model, table, contrast in `DESCRIPTIVE`, subset, target in (pom, iso), metric in METRICS: one row in the same column format as section 2 (`| model | table | contrast | subset | target | metric | mean | hier CI | cluster CI | verdict |`), with the verbatim descriptive sentence and "Mean is raw A minus B; for rank_pct a negative mean favours A."
- Section 2c `## 2c. Agreement grid (descriptive)`: one `agreement_grid` per table, rows = (model, contrast, subset) in section-2b order, label `"{model}: {contrast label} ({subset})"`, from the same results dict as 2b (compute once, reuse). Missing model -> one row of `pending` cells.

- [ ] **Step 1: Write the failing tests** in `src/test_s2.py`, reusing the synthetic-frame builder that `test_report_build` already uses:
  - `test_pair_target`: `_pair(frames, "d", M, runs, tg="iso")` returns frames whose `target` column is all `"iso"`; default call returns `"pom"`.
  - `test_report_all_metrics_sections`: `build(...)` text contains `"## 2b. All-metric contrasts (descriptive)"`, `"## 2c. Agreement grid (descriptive)"`, the verbatim descriptive sentence, a section-1 header line containing `"| top1 | top5 | rank_pct | nn_jaccard |"`, and the 2b block contains at least one line containing `"| iso | rank_pct |"`.
  - `test_report_pending_model_all_sections`: with a ladder that includes a model absent from `frames`, every new section shows `pending` for it and `build` does not raise.
  - `test_primary_section_unchanged`: BEFORE changing `s2_report.py`, run the committed `build` on the synthetic inputs and save its section-0 table lines (the lines starting with `"| "` between `"## 0."` and `"## 1."`) as a literal list in the test. After the change, assert the new section-0 table lines equal that list exactly, and that the pointer sentence appears in section 0.
- [ ] **Step 2: Run** `.venv-llm/bin/python -I src/test_s2.py`; expected failures on the new tests.
- [ ] **Step 3: Implement** in `src/s2_report.py` as specified above. Compute the 2b results once into a dict keyed `(M, tname, cid, sn, tg, m)` and pass it to both 2b and 2c.
- [ ] **Step 4: Run** `.venv-llm/bin/python -I src/test_s2.py`; expected `ALL STAGE 2 TESTS PASSED`. Also run `src/test_s1f.py`.
- [ ] **Step 5: Regenerate** with `.venv-llm/bin/python -I src/s2_report.py`. Verify: (1) `git diff results/v2/s2_conclusions.md` removes no line from sections 0, 2 and 3 apart from the old section-1 table lines; (2) the old section-1 numbers (pom top1, pom top5, iso nn_jaccard per model and reference) all reappear verbatim in the new section-1 tables (write a 10-line throwaway check in the scratchpad, not in the repo, and paste its output in the report).
- [ ] **Step 6: Commit** `src/s2_report.py src/test_s2.py results/v2/s2_conclusions.md` with message "s2 report: all four metrics on both targets, combinations table, descriptive contrasts and agreement grid".
