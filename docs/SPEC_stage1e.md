# Stage 1e spec: fix the review findings, clean v2 rerun, freeze the protocol

ROOT = the repository root.

**Read first:**
- all of `docs/SPEC_stage1*.md`
- the code in `src/`
- the review findings below

**Safety rules:**
- Run Python as `ROOT/.venv-llm/bin/python -I`, with `HF_HOME=ROOT/data/hf_cache`.
- Load only the already-downloaded pinned models, from the local snapshot: `use_safetensors=True`, `trust_remote_code=False`. No network access and no installs.
- No em dashes in any text you write.

## Versioning (most important rule)
**v1 stays exactly as it is.** Every existing file in `src/`, `data/features/`, `data/processed/` and `results/` stays untouched, so v1 numbers remain reproducible.
1. First copy `src/` to `src_v1/`, unchanged, as the frozen record of the code that produced v1.
2. Then fix the code in `src/`. Make every output location configurable through one setting, `RT_VERSION` (default `v2`):
   - features go to `data/features_v2/`
   - changed processed files go to `data/processed_v2/`; files that don't change are read from `data/processed/`
   - results go to `results/v2/`
   - figures go to `results/v2/figs/`
3. Writing anywhere in the v1 locations is a bug.

## Fixes (from the code review)
1. **Random-init model in fp32.** `AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)` (or `.float()` after init) in both extraction paths. Assert that the parameter dtype is float32 for every model before extraction.
2. **Name cleaning.** The current trailing-qualifier regex also strips real substituents (for example "benzene, (1-ethoxyethoxy)-" became "benzene").
   - Strip only stereo/isomer qualifiers: a trailing `, (...)-` whose parenthesized content matches stereo descriptors only. That means combinations of `+`, `-`, `±`, `+-`, `r`, `s`, `e`, `z`, `d`, `l`, `dl`, `rs`, `cis`, `trans`, `alpha`, `beta`, digits, commas, spaces and the words "mixed isomers" or "isomers".
   - Also strip a CAS-style or "(mixed isomers)" tail.
   - Log every name that changes vs. raw, and every v1-to-v2 change.
   - **Check:** no two distinct molecules may share a prompt name unless their raw names were already identical. Report any that do.
3. **Name type** must be computed from the **prompt name** the models see, not the raw name. Report how many molecules change type vs. v1.
4. **PCA.** Use `svd_solver="full"` everywhere (it's exact; runtime is fine for 1536 dims and about 4,000 rows).
5. **chem_fp descriptor imputation:** use train-split medians, computed inside each split's pipeline, not all-molecule medians.
   - If chem_fp is precomputed once globally, impute at eval time with the train median.
   - Keep the rest of the recipe: Morgan 2048 bits unstandardized, RDKit 2D descriptors z-scored on train and clipped at ±10.
6. **`sub_fs`:** assert the input isn't already a subset (it has no `.pos`), or make it compose correctly. Add a unit test.
7. **Reporting:**
   - The primary across-split numbers are the **mean ± sd over struct_s1..s4** (struct_s0 is the layer-selection split).
   - Also report the 5-split mean alongside.
   - Same rule for namefam: namefam_s1..s4 primary, s0 alongside. Layers are still chosen on struct_s0 only.
8. **Spec text:** add to `docs/PROTOCOL_v2.md` (Part F) that retrieval compares the centered prediction against test targets centered by the train mean of Y.

## Rerun under v2
**Extraction**, with fixed names and fp32 everywhere, at the same pinned revisions:
- base_A, inst_A, rand_A (last token)
- base_A_mean, inst_A_mean, rand_A_mean (name-span mean)
- base_B
- base_IUPAC, inst_IUPAC, base_ID, if their inputs changed (check; if they didn't change, copy the v1 arrays into features_v2 and say so)
- MiniLM name and A
- chem_fp (imputation as above)
- letters (computed at eval time as before)

Log 5 token-span examples for a human check.

**Evaluation:** rerun the full pipelines of stages 1b (Parts A-E), 1c and 1d, with the same configs and settings except for the fixes, writing to `results/v2/`.
- Rebuild the namefam splits with the v2 prompt names, using the same τ rule.
- Recompute best layers on struct_s0 under v2.

## Part F: compare and freeze
1. **`results/v2/v1_vs_v2.md`:** side-by-side tables, v1 vs. v2, for:
   - the s1b headline (both targets: top1, top5, rank_pct, nn_jaccard)
   - the best layers
   - the added-value deltas, including trained minus random
   - the common/systematic deltas
   - the s1d namefam headline and deltas

   Mark any change > 0.01 (top1, top5, nn_jaccard) or > 0.003 (rank_pct), and **flag any conclusion that changes**:
   - letters vs. base_A_mean overall
   - the common-name edge on struct and namefam
   - added value over letters vs. the random control
   - nothing over chem_fp
2. **`docs/PROTOCOL_v2.md`:** the frozen protocol, written as a self-contained method description that someone could reimplement. It covers:
   - data and names (with the cleaning rule)
   - targets
   - splits (struct and namefam, with seeds)
   - features and extraction (prompt, pooling, layers, dtype, pinned revisions)
   - the wproc method and centering
   - the metrics
   - added value
   - reporting (s1..s4 primary)
   - controls

   Stage 2 models will run through exactly this protocol.

## Runtime
Estimate first. Extraction was about 9 minutes per run in v1. If the total looks over 3 hours, do the extraction and struct_s0 first and report timing, then continue.

## Report back
- What changed in the code, as a list of files and what each fix does.
- The name-change log summary.
- Runtime.
- The full v1 vs. v2 tables and the list of flagged changes.
- Any failed checks.
- Anything that looks off.
