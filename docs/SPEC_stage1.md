# Stage 1 spec: laptop pilot (Qwen2.5-1.5B base and Instruct)

ROOT = the repository root. Stage 0 outputs are in `ROOT/data/processed/` (read `ROOT/data/processed/coverage_report.md` and `ROOT/docs/SPEC_stage0.md` first).

Env: `ROOT/.venv-llm` (Python 3.12, torch with MPS, transformers 5.x, sentence-transformers, scikit-learn, scipy, pandas, pyarrow, rdkit, matplotlib). Use it for everything in this stage. Don't touch `.venv-pom`.

## Safety rules (mandatory, same as stage 0)
- Scripts in `ROOT/src/` only, run with `ROOT/.venv-llm/bin/python -I`. Share helpers through `ROOT/src/common_s1.py`, using the `sys.path.insert(0, dirname(abspath(__file__)))` pattern.
- **Hugging Face:**
  - Set `HF_HOME=ROOT/data/hf_cache`.
  - Download only these three models, pinned to these revisions:
    - `Qwen/Qwen2.5-1.5B` @ `8faed761d45a263340a0528343f099c05c9a4323`
    - `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
    - `sentence-transformers/all-MiniLM-L12-v1` (log the revision you got)
  - Always load with `use_safetensors=True` and `trust_remote_code=False`. Never load `.bin` or pickle files.
- No other network access.
- Disk: about 51 GB free. Keep total new disk use under 15 GB. Store hidden states as float16.

## Part A: features (`s1_extract.py`, `s1_baselines.py`)

**Molecule set:**
- `N_named` = molecules with a non-null `name`, plus a non-NaN Isomap row and a POM row.
- The ID-only and IUPAC variants use their own subsets: molecules with a real CID, and molecules with an IUPAC name.
- Save the mol_id list for each variant next to its features.

**LLM hidden states.** One molecule per forward pass, with no padding. Use device `mps`, compute in float32, and set `output_hidden_states=True`. Take the hidden state at the **last token** of the input from every element of `hidden_states` (embedding output plus every layer; 29 entries for Qwen2.5-1.5B with hidden size 1536). Save each run as `ROOT/data/features/<run>.npy`, float16, shape (n, 29, 1536), plus `<run>_mol_ids.npy`. Feed the plain text exactly as written: no chat template and no special tokens beyond what the tokenizer adds by default. Record the tokenizer's `add_bos_token` behavior.

| run | model | input text |
|---|---|---|
| `base_A` | base | `The smell of {name} is` |
| `base_B` | base | `{name}` |
| `base_ID` | base | `The smell of compound CID {cid} is` |
| `base_IUPAC` | base | `The smell of {iupac} is` |
| `inst_A` | Instruct | `The smell of {name} is` |
| `inst_IUPAC` | Instruct | `The smell of {iupac} is` |
| `rand_A` | `AutoModelForCausalLM.from_config(base config)` after `torch.manual_seed(0)`, using the base tokenizer | `The smell of {name} is` |

Sanity checks to log:
- The base model's top-5 next tokens for `The smell of vanillin is` and `The smell of limonene is`.
- Max/min/any-NaN per run.
- Wall time per run.

**Baselines** (`ROOT/data/features/`):
- `minilm_name.npy`: all-MiniLM-L12-v1 sentence embedding of `{name}` (384-d).
- `minilm_A.npy`: the same, of `The smell of {name} is`.
- `chem_fp.npy`: Morgan fingerprint (radius 2, 2048 bits) concatenated with standardized RDKit 2D descriptors (`Descriptors.descList`; replace NaN/inf with the column median). Standardization is redone inside each split in Part B, so save the raw descriptors here. Covers all 4,983 molecules.
- Letters-only is computed inside Part B (it must be fit on train only): character n-gram TF-IDF (`analyzer='char_wb', ngram_range=(1,4), min_df=2, sublinear_tf=True`) of the name string, then TruncatedSVD to 512 components fit on train. Do the same on the IUPAC string for the IUPAC comparison.

## Part B: evaluation (`s1_eval.py`)

**Splits:** `struct_s0..s4` (primary: twin-free connected-component splits, where no test molecule has a train neighbour at Tanimoto >= 0.7), `cluster_s0` (Butina, for reference), `murcko_s0`, `random_s0`, from `splits.parquet`.

**Targets:**
- `pom` = `target_pom_exp1.npy` (256-d). Also run `pom_exp2` on `struct_s0` only, as a robustness check.
- `iso` = `target_labels_isomap32.npy` (32-d).

**Feature sets:**
- every layer of every LLM run
- `minilm_name`, `minilm_A`
- `chem_fp`
- `letters_name`, `letters_iupac`

**For each (feature set, layer, target, split), on that feature set's molecule subset:**
1. Train and test rows come from the split.
2. Center X on the train mean. PCA fit on train only (sklearn PCA, svd_solver='randomized', random_state=0) to k components. k values:
   - `pom`: {64, 256, 512}
   - `iso`: {32, 256}
   - If k is at least the feature dimension or the number of train rows, use min(dim, n_train - 1).
3. Center Y on the train mean.
4. **Procrustes with one global scale:**
   - `M = Xtr.T @ Ytr`
   - `U, S, Vt = svd(M, full_matrices=False)`
   - `R = U @ Vt`
   - `s = S.sum() / (Xtr**2).sum()`
   - `Yhat_te = s * Xte @ R`
   - This works for k ≥ d and for k < d. Write a unit test on synthetic data: Y = s0·X·Q0 + small noise, with Q0 orthogonal, must give back Q0 and s0.
5. **Ridge** comparison: `RidgeCV(alphas=np.logspace(-2,4,13))` on the same PCA-k Xtr to Ytr, predicting Yhat_te.
6. **Shuffled control:** permute Ytr rows (seed 0) before fitting Procrustes, then evaluate against the true Yte. Procrustes only, k=256 for pom and k=32 for iso, and for LLM runs at every 4th layer plus the last.
7. **Metrics on test:**
   - `top1`, `top5`: for each test row, rank all test targets by cosine similarity to Yhat_te. A hit is when its own target is in the top 1 or top 5. Also log `chance1 = 1/n_test`.
   - `mean_rank` (1-based, lower is better).
   - `dim_r`: mean over target dimensions of the Pearson r between Yhat_te and Yte (the Mascart-style held-out correlation).
   - `cca_heldout`, `cca_train` (Procrustes rows only, k=256 for pom, 32 for iso):
     - CCA between X (PCA-50 of the same features, fit on train) and Y (PCA-50 of the target, fit on train; for iso use all 32).
     - Regularized: add 1e-3·I to each covariance.
     - Weights come from train. `cca_train` = sum of squared train canonical correlations. `cca_heldout` = sum of squared correlations between the projected test X and Y components.
8. **Label probe** (separate from rotation; once per feature set, layer and split, using the PCA-256 X):
   - Multi-output ridge regression (`Ridge(alpha=a)`, alpha picked on a 10% inner validation slice of train from logspace(-1,4,6)) from X to the 138 binary labels.
   - `auroc138` = macro AUROC over labels with at least 5 positives in both train and test. Log how many labels were used.
   - `auroc_lf113` = the same probe trained and tested on the Leffingwell subset (lf113_mask) with the lf113 labels, labels with at least 5 positives in both.
   - For LLM runs, compute the label probe at every layer for struct splits, and only at the best-by-POM-top1 layer for murcko/random.

**Output:** `ROOT/results/s1_results.csv` in long format with columns `feature_set, run, layer, rel_depth, target, split, k, method, control, metric, value, n_train, n_test`. `rel_depth = layer / 28` for LLM runs, NaN otherwise. Write rows incrementally, and make reruns skip rows that already exist (the key is every column except value, n_train and n_test).

Speed note: 7 LLM runs × 29 layers × 8 splits is about 1,400 PCA fits. Cache the PCA per (feature set, layer, split, k) within a process. If the total runtime estimate is over 3 hours, tell me before running everything: run struct_s0 completely first and report its timing.

## Part C: summaries and plots (`s1_summarize.py`)

1. `ROOT/results/s1_summary.md` with tables, means ± sd over the 5 struct splits unless noted:
   - **Headline table:** target `pom` and `iso`, k=256 (iso k=32), Procrustes, top1/top5/dim_r. Rows:
     - shuffled control
     - rand_A at its best layer
     - letters_name
     - base_ID at its best layer
     - minilm_name, minilm_A
     - chem_fp
     - base_A at its best layer
     - inst_A at its best layer
     - base_B at its best layer

     Give the best layer and rel_depth, and pick the best layer on struct_s0 only so the other four splits are a fair estimate. Also list chance1.
   - **Ridge vs. Procrustes** for base_A at its best layer.
   - **Common vs. systematic:** base_A top1 split by name_type on the test molecules, struct splits. Also base_A vs. base_IUPAC vs. letters_name vs. letters_iupac on the molecules that have both a name and an IUPAC name.
   - **Split comparison:** base_A best layer on struct vs. Butina cluster vs. murcko vs. random.
   - **Label probe:** auroc138 and auroc_lf113 for each row of the headline table. Note that Text2Smell's Leffingwell table reports MoLFormer 0.84 and Claude Sonnet 4.5 0.79 (generated ratings, a different protocol). Mark the comparison as rough.
   - **k sweep** for base_A best layer.
   - `pom_exp2` robustness for base_A.
   - **CCA shared dimensions** (held-out and train) for base_A best layer, chem_fp and minilm_name, with Mascart's reference values: fine-tuned MiniLM vs. POM about 15, DeepNose vs. POM about 21. Those were in-sample on all molecules, so compare with our train number and note it.
2. **Figures** (PNG at 200 dpi, plus SVG), in `ROOT/results/figs/`:
   - `fig_layers_<target>.png` for pom and iso: x = relative depth (0 to 1), y = top1 (Procrustes, struct splits, mean with a ±1 sd band).
     - **Lines:** base_A, inst_A and rand_A, in colors `#257de0`, `#f47230` and `#00b894`, 2px lines.
     - **Label each line directly** at its right end, in dark gray text (#191919), not the series color. Also add a small legend.
     - **Horizontal dashed reference lines** in `#9c9c9c`, 1px, each labeled with small gray text at the left: letters_name, chem_fp, minilm_name and the shuffled control (use their mean values).
     - Recessive light-gray y-grid only, no top or right spines. Title: what is plotted. Y label: "Top-1 retrieval (held-out, structure split)".
   - `fig_layers_auroc.png`: the same layout for auroc138.
   - `fig_names.png`: a grouped bar chart of top1 for base_A on common vs. systematic names, with letters_name alongside.
   - Look at every figure after saving it (open the PNG) and fix overlapping labels.

## Verification to report back
- The Procrustes unit test passing.
- The sanity next-token outputs.
- A runtime table.
- The headline table pasted in full.
- Any NaNs, failed fits or skipped rows.
- Any deviation from this spec, and why.

## Addendum: name cleaning (applies to every name-based input)
Build a `prompt_name` from `name` by stripping trailing CAS-style qualifiers. Remove a trailing `, (e)-`, `, (z)-`, `, (3z)-`, `, (+-)-`, `, (r)-`, `(mixed isomers)` and similar: regex `,\s*\([^)]*\)-?\s*$`, applied repeatedly, plus a literal `(mixed isomers)` removal. Also strip whitespace. Use `prompt_name` in the `{name}` slot and in letters_name. Log 20 before/after examples and the count changed. Don't change the `iupac` strings.
