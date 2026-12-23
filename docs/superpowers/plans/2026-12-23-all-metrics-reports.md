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

### Task 3: Stage 2 leftovers and review carry-overs

Added 2026-12-23 after Tasks 1 and 2 (user asked what item 15 of the stage 2 rulings needs; controller folded it in here).

**Files:**
- Modify: `src/s2_extract_mlx.py`, `src/s2_compare.py`, `src/s2_report.py`, `src/s1f_report.py`, `scripts/s2_ladder.sh`, `docs/PROTOCOL_v2.md` (section K), `README.md`
- Test: `src/test_s2.py`, `src/test_s2_mlx.py`, `src/test_s1f.py`

**Interfaces:**
- Produces in `src/s2_extract_mlx.py`: `row_status(row_f32: np.ndarray) -> str` returning `"ok"` (finite and finite after fp16 cast), `"fp16_overflow"` (finite in float32 but not after the fp16 cast), or `"nonfinite_input"` (not finite in float32); and `disk_ok(need_bytes: int, free_bytes: int, reserve_bytes: int = 2 * 1024**3) -> bool` (True iff `free_bytes >= 1.1 * need_bytes + reserve_bytes`).

- [ ] **Step 1: Write failing tests**
  - `src/test_s2_mlx.py` (must run without model weights): `row_status(np.ones((3,4),np.float32)) == "ok"`; `row_status(np.full((3,4),7e4,np.float32)) == "fp16_overflow"`; a row containing `np.nan` and a row containing `np.inf` both give `"nonfinite_input"`; `disk_ok(10, 10 + 2*1024**3) is False`; `disk_ok(10, 12 + 2*1024**3) is True`.
  - `src/test_s2.py`: `test_own_layer_rows_and_disclosure` on synthetic per-query frames (reuse the existing builder) asserting the own-layer rows use each side's own best layer and the disclosure sentence names each shifted layer; `test_compare_pending_without_untagged` asserting the own-layer block renders `pending` (no KeyError) when the candidate's untagged frame is missing; `test_pair_target` extended with f and g on iso (every returned frame has `target == "iso"`); fix the dead `or` alternative in the random-weights label assert (assert `"rand_A_mean (random weights)"` alone); `test_bridge_all_metrics_descriptive` asserting each bridge's markdown has a descriptive block with rows for pom rank_pct, pom nn_jaccard, iso top1, iso top5, iso rank_pct, and that `equivalent()` is still called on exactly the original 6 rows.
  - `src/test_s1f.py`: section 5 with a missing `res` key renders `pending` (no KeyError).
- [ ] **Step 2: Run** the three test files; expected: the new tests fail.
- [ ] **Step 3: Implement**
  - `s2_extract_mlx.py`: per row, `row_status`; `"nonfinite_input"` raises `RuntimeError` naming the molecule index and layer immediately (no float32 retry); only `"fp16_overflow"` triggers the existing float32 fallback. Before each `open_memmap`, compute need = rows x entries x dim x itemsize and `sys.exit` with a clear message (free, need) if `not disk_ok(need, shutil.disk_usage(dir).free)`. If `mlx.core` has `set_cache_limit`, call it with 2 GiB at start and record the value in the meta json as `mlx_cache_limit_bytes` (numerics are unchanged; verify by re-extracting q1p5b_4bit_mean into a scratch S2_FEAT dir and checking `np.array_equal` with the existing file, then delete the scratch copy).
  - `s2_compare.py`: own-layer block renders `pending` when either untagged frame or best-layer entry is missing. Add a descriptive per-bridge table "Information only: remaining metrics at the reference's layers (not part of the verdict)" with pom rank_pct, pom nn_jaccard, iso top1, iso top5, iso rank_pct, same columns as the verdict table; the verdict still uses only the 6 original rows. Mention "rank_pct: lower is better".
  - `s2_report.py`: 2b `r is None` cell uses the section-0 rule (`pending` if a partner frame is missing, else `n/a`); `_rand_controls` keeps only controls whose frame exists; section 3 includes the new descriptive bridge rows.
  - `s1f_report.py`: section 5 uses `res.get(...)`.
  - `scripts/s2_ladder.sh`: make it the complete stage 2 sequence in run order: 0.5B and 0.5B-rand extraction, 1.5B bf16 extraction, 3B bf16 and 3B rand, MLX 1.5B/3B/7B, `s2_eval.py --bases`, every per-run eval, all three bridge evals with `--layers-from ... --tag bridge`, `s2_compare.py`, `s2_report.py`; then a commented-out 14B block (download step as a comment only, `test_s2_mlx.py`, extract, eval, compare, report). Read flags from each script's argparse; do not invent flags. No absolute paths.
  - `docs/PROTOCOL_v2.md` section K and `README.md`: one line each pointing to `scripts/s2_ladder.sh` and `requirements-mlx.txt`. Update README's stale status lines to match the current state (stage 2 done for 0.5B to 7B, 14B pending), without adding result numbers.
- [ ] **Step 4: Run** all test files: `src/test_s2.py`, `src/test_s1f.py`, `src/test_s1e.py`, `src/test_s1b_auroc.py`, `src/s1_procrustes.py` with `.venv-llm/bin/python -I`; `src/test_s2_mlx.py` with `.venv-mlx/bin/python -I`.
- [ ] **Step 5: Regenerate** `s2_compare.py`, `s2_report.py`, `s1f_report.py`. Verify: no existing number in any of the three md files changes (diff removes only lines that are re-emitted identically or the pending/n/a wording), bridge verdicts and worst bounds unchanged (0.0075, 0.0174, 0.0189).
- [ ] **Step 6: Commit** in logical commits (extractor hardening; compare/report/s1f fixes and regenerated md; ladder script and docs).
