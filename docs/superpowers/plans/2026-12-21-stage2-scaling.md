# Stage 2 (local scaling ladder) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the frozen stage 1f protocol on Qwen2.5 0.5B, 3B, 7B and 14B on this Mac, after showing that lower precision (bf16, 4-bit) does not change the answer.

**Architecture:** Add a small stage 2 layer next to the v2 code. It has:
- a model registry (`common_s2.py`);
- two extractors writing the same feature format (`s2_extract.py` for torch, `s2_extract_mlx.py` for MLX);
- a per-run evaluator that reuses the stage 1b/1c/1d helpers and works for any layer count (`s2_eval.py`);
- an equivalence check for precision pairs (`s2_compare.py`);
- a final report (`s2_report.py`) built on `s1f_stats.paired_delta`.

Nothing in stage 1 code or results changes.

**Tech Stack:** Python 3.12. `.venv-llm`: torch MPS, transformers 5.27, sklearn, pandas. A new `.venv-mlx` (mlx + mlx-lm, pinned) used only for 4-bit extraction.

**Spec:** this plan's Design section, plus `docs/PROTOCOL_v2.md` (the frozen protocol; sections A-J). The user delegated technical design ("Claude is in charge of technical work"); the rulings are recorded in the SDD ledger.

## Design

- **Primary feature: `_mean` only.** Hidden states are mean-pooled over the name tokens of "The smell of {prompt_name} is", the same as `base_A_mean`. That is the feature in the stage 1f primary family. Last-token runs are not extracted (YAGNI).
- **Models (base only; instruct is not in the primary family):**

  | run | repo @ rev | backend / dtype | init |
  |---|---|---|---|
  | `base_A_mean` (existing) | Qwen/Qwen2.5-1.5B @ 8faed761d45a263340a0528343f099c05c9a4323 | hf / fp32 | pretrained |
  | `q1p5b_bf16_mean` | same | hf / bf16 | pretrained |
  | `q0p5b_mean` | Qwen/Qwen2.5-0.5B @ 060db6499f32faf8b98477b0a26969ef7d8b9987 | hf / fp32 | pretrained |
  | `q0p5b_rand_mean` | same config | hf / fp32 | random, seed 0 |
  | `q3b_bf16_mean` | Qwen/Qwen2.5-3B @ 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b | hf / bf16 | pretrained |
  | `q3b_rand_bf16_mean` | same config | hf / bf16 | random, seed 0 |
  | `q1p5b_4bit_mean` | mlx-community/Qwen2.5-1.5B-4bit @ df5d0cfe2b3cab6481bc34dd4474be883bfec031 | mlx / 4-bit | pretrained |
  | `q3b_4bit_mean` | mlx-community/Qwen2.5-3B-4bit @ 76ae31041917ee0ef78284988aca339694acb7e9 | mlx / 4-bit | pretrained |
  | `q7b_4bit_mean` | mlx-community/Qwen2.5-7B-4bit @ fd815ff0a73b38d0fb29c00a57cca80fe778462c | mlx / 4-bit | pretrained |
  | `q14b_4bit_mean` | mlx-community/Qwen2.5-14B-4bit @ 0f1738aed0547c024ae7bde3e017c041a255789f | mlx / 4-bit | pretrained |

  The reasons for these precisions: 3B in fp32 (about 12 GB) does not fit safely in 16 GB of memory, and 7B/14B fit only at 4-bit.
- **Precision bridges, decided before any results.** Three pairs are compared, each candidate against its reference:
  1. `q1p5b_bf16_mean` vs `base_A_mean`
  2. `q1p5b_4bit_mean` vs `base_A_mean`
  3. `q3b_4bit_mean` vs `q3b_bf16_mean`

  The candidate is evaluated at the reference's best layers. A pair is EQUIVALENT only if, for each of pom top1, pom top5 and iso nn_jaccard, on both tables (struct s1..s4 and namefam20 s0..s19), both the hierarchical and the molecule-cluster 95% CI of (candidate minus reference) lie inside [-0.02, +0.02].
  - If bridge 1 fails, `q3b_bf16_mean` results are exploratory.
  - If bridge 2 or 3 fails, all 4-bit results (7B, 14B) are exploratory, and the GPU stage (bf16) becomes the authority for those sizes.
- **Layer choice (unchanged rule).** Each run picks its layers on struct_s0 only, from every hidden_states entry (n_layers + 1 of them, embeddings included):
  - pom: wproc k=256 top1
  - iso: wproc k=256 nn_jaccard

  The highest score wins; ties go to the lower layer. `rel_depth = layer / num_hidden_layers`.
- **Stage 2 primary family (fixed now, before results).** For each trained model M (0.5B, 1.5B fp32, 3B bf16, 7B 4-bit, 14B 4-bit), on struct_v2 (s1..s4) and namefam20 (s0..s19), target pom, metrics top1 and top5:
  - (a) M vs letters_name, common subset;
  - (d) letters_name+M vs letters_name@named, all;
  - (f) letters_name+M vs letters_name+rand_M, all, only where a random control exists (0.5B, 1.5B, 3B);
  - (h) M vs base_A_mean (1.5B fp32), all and common, for M ≠ 1.5B.

  The verdict rule is identical to stage 1f (both CIs exclude 0 on the same side; nominal, not multiplicity-adjusted). Everything else is exploratory. Robustness: rerun the family with struct_s0 test molecules removed, as in 1f.
- **Storage.** float16 in `data/features_v2/<run>.npy`, shape (N_named, n_layers+1, hidden). After the cast, assert there is no inf or NaN and log max|value| per layer. If the cast overflows, store that run as float32 instead and record it in the meta json. Every run writes `<run>_mol_ids.npy` and `<run>_meta.json`.

## Global Constraints

- Run Python as `.venv-llm/bin/python -I` (MLX: `.venv-mlx/bin/python -I`); `HF_HOME=data/hf_cache` (set by `common_s1`); local snapshots only, no network from scripts.
- `use_safetensors=True`, `trust_remote_code=False`; `torch.load` only with `weights_only=True`; no pickle/.bin/.pt weights are ever loaded.
- Never write to v1 locations (call `guard_write` before every output write). Never modify stage 1 result files or existing feature files.
- Prompt: `"The smell of " + prompt_name + " is"`; name span = tokens whose character range overlaps the name (same rule as `s1b_extract_mean.embed_mean`).
- wproc protocol and metrics exactly as `s1b_eval` / `s1c_perquery` (PCA `svd_solver="full"` on train, whiten by train std, Procrustes + scale, k=256, Y centred by train mean). Restricted to named molecules.
- Statistics only through `s1f_stats.paired_delta` (B=2000, seed 0).
- No em dashes in any written text (reports, docs, comments).
- Downloads are done by the controller after the user's OK, never by implementers.

## Review Focus

1. **A model whose hidden size or layer count differs from 1.5B.** It must work without any `29`/`1536`/`28` constant. The test uses a fake 3-layer array.
2. **fp16 overflow in large-model activations.** It must raise `OverflowError` and fall back to float32, never write inf silently. The test feeds 7e4.
3. **MLX hidden-state convention.** It must match HF `output_hidden_states`: n_layers+1 entries, entry 0 = embeddings, last = after the final norm. The Task 4 test compares against HF fp32.
4. **Precision pair evaluated at its own layers instead of the reference's.** That would confound precision with layer choice. The Task 3 test asserts that the layer recorded in the frame equals the reference's.
5. **Tokenizers in the mlx-community repos differ from the official one.** Spans would differ. Task 4 asserts identical input_ids for every prompt against the 1.5B tokenizer.

---

### Task 1: Registry, torch extractor, bf16 1.5B run

**Files:**
- Create: `src/common_s2.py`, `src/s2_extract.py`, `src/test_s2.py`

**Interfaces:**
- Produces: `common_s2.RUNS: dict[str, dict]` with keys `repo, rev, backend ("hf"|"mlx"), dtype ("fp32"|"bf16"|"4bit"), init ("pretrained"|"random"), size ("0.5B"|"1.5B"|"3B"|"7B"|"14B"), ref (run id or None), rand (run id or None)`. Values come from the Design table. `base_A_mean` has `ref=None, rand="rand_A_mean"`. `ref` is the bridge reference for precision runs; `rand` is the random control of a trained run.
- `common_s2.to_fp16_checked(a: np.ndarray) -> tuple[np.ndarray, list[float]]`: returns the fp16 array and the max|value| per layer (axis 1). Raises `OverflowError` if the cast gives inf or NaN.
- `common_s2.name_span(offsets: list[tuple[int,int]], a: int, b: int) -> list[int]`
- `common_s2.feat_paths(run) -> (npy, mol_ids, meta)`
- `s2_extract.py RUN [RUN ...]`: CLI. Skips a run whose three files exist. Writes atomically via `.tmp.npy` then `os.replace`, like `s1b_extract_mean`.

- [ ] **Step 1: Write failing tests in `src/test_s2.py`** (same plain-function style as `test_s1f.py`, with a `__main__` runner printing `ALL STAGE 2 TESTS PASSED`):
  - `test_registry`: every rev in RUNS equals the Design table string exactly. Every run with `ref` names a registered run. `RUNS["q1p5b_bf16_mean"]["ref"] == "base_A_mean"`.
  - `test_fp16_checked`: a (2,3,4) float32 array of 1.5 gives max list [1.5,1.5,1.5]. Any 7e4 entry raises OverflowError. A NaN raises OverflowError.
  - `test_name_span`: for "The smell of vanillin is" with offsets from the local 1.5B tokenizer, `name_span` equals the selection `s1b_extract_mean.embed_mean` makes (re-derive inline with the same rule; do not import that script, it runs on import). Check 3 names: "vanillin", "ethyl butanoate", "(e)-2-hexenal".
  - `test_extract_reproduces_base_A_mean`: the new extractor in fp32 on the first 20 `base_A_mean` molecules, cast to fp16, matches `base_A_mean.npy[:20]` with `np.allclose(rtol=2e-3, atol=2e-3)`. Shape (20, 29, 1536) is read from the config, not hard-coded.
- [ ] **Step 2: Run** `.venv-llm/bin/python -I src/test_s2.py`. Expected: fails (no module common_s2).
- [ ] **Step 3: Implement** `common_s2.py` and `s2_extract.py`.
  - Loading: pretrained runs use `AutoModelForCausalLM.from_pretrained(snap_path(repo, rev), use_safetensors=True, trust_remote_code=False, dtype=...)`. Random runs use `torch.manual_seed(0)` then `from_config(cfg, dtype=...)`.
  - Assert every parameter and buffer has the registry dtype.
  - Shapes come from `config.num_hidden_layers + 1` and `config.hidden_size`.
  - Meta json fields: run, repo, rev, dtype, init, n_layers, hidden, stored_dtype, max_abs_per_layer, span_tokens_mean/max, wall_s, sanity_next_tokens (top 5 for "The smell of vanillin is" for pretrained runs).
- [ ] **Step 4: Run tests.** Expected: `ALL STAGE 2 TESTS PASSED`. Also rerun `src/test_s1f.py` (unchanged pass).
- [ ] **Step 5: Run the extraction** `.venv-llm/bin/python -I src/s2_extract.py q1p5b_bf16_mean` (about 10 to 15 min). Expected: the meta json exists, stored_dtype float16, no overflow.
- [ ] **Step 6: Commit** `stage 2 task 1: model registry, torch extractor, bf16 1.5B features`.

### Task 2: Per-run evaluator

**Files:**
- Create: `src/s2_eval.py`; Modify: `src/test_s2.py`

**Interfaces:**
- Consumes: `common_s2.RUNS`, `feat_paths`; `s1b.pca_scores`, `s1b.whiten`, `s1b.jaccard_info`, `s1b.block_Z`, `s1b.ridge_alpha_fit`, `s1b.T`; `pq.perquery`, `pq.frame`, `pq.letters_cos`; `s1d_eval.select_splitset` logic for loading namefam20 columns (import `s1d_eval` and call `select_splitset("namefam20")`).
- Produces:
  - `s2_eval.py RUN [--layers-from REF] [--tag TAG]`. It writes `results/v2/s2/<run>[@<tag>]_perquery.parquet`, with the `pq.frame` columns plus a `rel_depth` column. It also merges `{run[@tag]: {"wproc_pom": L, "wproc_iso": L, "n_layers": n}}` into `results/v2/s2_best_layers.json`.
  - `s2_eval.py --bases` writes `results/v2/s2/_bases_perquery.parquet`: wproc letters_name and chem_fp, plus ridge letters_name@named and chem_fp@named, on all struct and namefam20 splits.
  - `s2_eval.best_layer(scores: dict[int, float]) -> int`: max score, ties go to the lower layer.
  - Rows cover: wproc at the chosen layers (pom, iso) on struct_s0..s4 and namefam20_s0..s19; ridge_concat `letters_name+RUN` and `chem_fp+RUN` (k = 512) on the same splits.

- [ ] **Step 1: Write failing tests:**
  - `test_best_layer`: `best_layer({0:.1, 3:.5, 5:.5})` returns 3.
  - `test_eval_any_shape`: a fake 3-layer, 8-dim feature set on 300 molecules runs the struct_s0 sweep without error and records n_layers 2 (monkeypatch the feature registry with a tmp array; no file writes outside a tmp dir).
  - `test_reproduces_stage1` (slow; skipped unless `S2_SLOW=1`): `s2_eval base_A_mean --tag repro` into a tmp results dir gives:
    1. best layers equal to `results/v2/s1b_best_layers.json["base_A_mean"]` (wproc_pom, wproc_iso);
    2. ranks for wproc pom/iso on struct_s0..s4 identical to the base_A_mean rows of `results/v2/s1c_perquery.parquet`;
    3. ranks for wproc and `letters_name+base_A_mean` ridge identical to `results/v2/s1d20_perquery.parquet` on all 20 namefam20 splits. Compare sorted by (split, target, mol_id), with `np.array_equal` on rank.
- [ ] **Step 2: Run tests.** Expected: fail.
- [ ] **Step 3: Implement `s2_eval.py`.** Restrict to named molecules as `s1d_eval.restricted_fs` does. Build the LLM feature set as `s1e.FS(run, run, "llm", ids, arr=np.load(npy, mmap_mode="r"))` with `.layers = list(range(n_layers+1))` set explicitly.
- [ ] **Step 4: Run** tests with `S2_SLOW=1`. Expected: all pass, including the stage 1 reproduction.
- [ ] **Step 5: Run** `s2_eval.py --bases`, `s2_eval.py base_A_mean`, `s2_eval.py rand_A_mean`, and `s2_eval.py q1p5b_bf16_mean --layers-from base_A_mean --tag bridge`.
- [ ] **Step 6: Commit** `stage 2 task 2: per-run evaluator for any model shape`.

### Task 3: Precision equivalence check

**Files:**
- Create: `src/s2_compare.py`; Modify: `src/test_s2.py`

**Interfaces:**
- Consumes: `s1f_stats.paired_delta`; the `results/v2/s2/*_perquery.parquet` files.
- Produces:
  - `s2_compare.equivalent(rows: list[dict], margin=0.02) -> bool`: True iff every row has `lo, hi, lo_clu, hi_clu` all inside [-margin, margin].
  - `s2_compare.layer_cosine(a, b) -> np.ndarray`: mean cosine per layer between two feature arrays on the same molecules.
  - `s2_compare.py` CLI: writes `results/v2/s2_precision.md` for every registered bridge whose two per-query files exist. For each bridge it gives the per-layer cosine table, a delta table (metric x table: mean, both CIs) and the verdict EQUIVALENT / NOT EQUIVALENT.

- [ ] **Step 1: Write failing tests:**
  - `test_equivalent`: a row with lo=-0.01, hi=0.019, lo_clu=-0.015, hi_clu=0.01 gives True. Changing hi_clu to 0.021 gives False.
  - `test_bridge_layers`: in the bridge per-query file, every wproc row's layer equals the reference's best layer for its target.
  - `test_layer_cosine`: identical arrays give all 1.0.
- [ ] **Step 2: Run tests.** Expected: fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run tests**, then `s2_compare.py`. Expected: `results/v2/s2_precision.md` with the bf16 bridge and a verdict.
- [ ] **Step 5: Commit** `stage 2 task 3: precision equivalence check (bf16 bridge)`.

> **Download gate.** Tasks 4-5 need the user's OK for: the mlx/mlx-lm packages from PyPI, Qwen2.5-0.5B (1.0 GB) and Qwen2.5-3B (6.2 GB) from Qwen, and the four mlx-community 4-bit repos (0.9 + 1.75 + 4.3 + 8.3 GB). Only `*.safetensors`, `*.json`, `merges.txt`, `vocab.json` and `tokenizer*` files are downloaded, at the pinned revs. The controller downloads them, and deletes each model's weights after extraction if disk is short (31 GB free at start).

### Task 4: MLX extractor

**Files:**
- Create: `src/s2_extract_mlx.py`, `src/test_s2_mlx.py`; `.venv-mlx` (`uv venv .venv-mlx --python 3.12`, then `uv pip install` with pinned `mlx`, `mlx-lm` and `pandas`, `pyarrow`; record exact versions in the meta json)

**Interfaces:**
- Consumes: `common_s2.RUNS`, `name_span`, `to_fp16_checked`, `feat_paths`. `common_s2` must import without torch (move the torch-only helpers into `s2_extract.py` if needed).
- Produces: `s2_extract_mlx.py RUN`. It writes the same three files with the same layout as `s2_extract.py`. Hidden states come from running the embedding, then each decoder layer in turn with the library's own causal-mask helper, then the final norm on the last entry, matching HF `output_hidden_states`.

- [ ] **Step 1: Write failing tests in `src/test_s2_mlx.py`:**
  - `test_matches_hf`: MLX loads the local HF 1.5B snapshot unquantized in float32. On 30 named molecules, its per-layer cosine to HF torch fp32 (read from `base_A_mean.npy`, fp16) is at least 0.999 at every layer, and the entry count is 29. Spans equal `name_span` on the HF tokenizer.
  - `test_tokenizer_identical`: for each downloaded mlx-community repo, input_ids for every prompt equal those of the 1.5B HF tokenizer.
- [ ] **Step 2: Run.** Expected: fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run tests.** Expected: pass.
- [ ] **Step 5: Commit** `stage 2 task 4: MLX extractor matching HF hidden_states`.

### Task 5: Run the ladder

**Files:** none new (runs only); update `results/v2/s2_precision.md` via `s2_compare.py`.

- [ ] **Step 1: Extract** in this order (each one: extract, check meta, then evaluate):
  `q0p5b_mean`, `q0p5b_rand_mean`, `q3b_bf16_mean`, `q3b_rand_bf16_mean` (torch); then `q1p5b_4bit_mean`, `q3b_4bit_mean`, `q7b_4bit_mean`, `q14b_4bit_mean` (MLX).
- [ ] **Step 2: Evaluate** each with `s2_eval.py RUN`. Bridges also get `--layers-from REF --tag bridge`.
- [ ] **Step 3: Run** `s2_compare.py`. Expected: verdicts for all three bridges.
- [ ] **Step 4: Commit** `stage 2 task 5: ladder features evaluated, precision bridges`. Commit only the md/json results; per-query parquet is gitignored.

### Task 6: Stage 2 report and protocol

**Files:**
- Create: `src/s2_report.py`; Modify: `src/test_s2.py`, `docs/PROTOCOL_v2.md` (new section K "Stage 2")

**Interfaces:**
- Consumes: `s1f_stats.paired_delta`; s2 per-query files; `s2_best_layers.json`; `s2_precision.md` verdicts (recomputed through `s2_compare`, not parsed from markdown).
- Produces: `results/v2/s2_conclusions.md` with these sections:
  0. Primary family, as in Design, plus the robustness rerun without struct_s0 test molecules. A model whose bridge failed is marked exploratory.
  1. Scaling table: per model (size, precision, best layer and rel_depth), pom top1/top5 and iso nn_jaccard, mean ± sd over splits, on both tables, all and common.
  2. Exploratory contrasts (g: chem_fp+M vs chem_fp@named; a on all/systematic).
  3. Precision bridges (verdicts copied from `s2_compare`).

- [ ] **Step 1: Write failing tests:** `test_report_build` builds the report from small synthetic per-query frames (2 models, 2 splits). It checks that section headers exist, that the f contrast is skipped for a model without `rand`, and that a model whose bridge failed carries the word "exploratory".
- [ ] **Step 2: Run.** Expected: fail.
- [ ] **Step 3: Implement**, then write PROTOCOL section K. It records the registry, the precision rule, the primary family and the storage rule.
- [ ] **Step 4: Run** tests (all four existing test files plus `test_s2.py`), then `s2_report.py`.
- [ ] **Step 5: Commit** `stage 2 task 6: conclusions report and protocol section K`.
