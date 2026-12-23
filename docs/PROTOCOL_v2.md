# PROTOCOL v2 (frozen)

Self-contained description of the retrieval protocol used in stage 1e (v2). A reader should be able to reimplement it from this text. Stage 2 models run through exactly this protocol. Code: `src/` (v2), frozen v1 code: `src_v1/`. Outputs: `data/features_v2/`, `data/processed_v2/`, `results/v2/`.

## A. Data and names
- **Molecules.** The 4,983 molecules of OpenPOM's curated GoodScents + Leffingwell merge (`curated_GS_LF_merged_4983.csv`; 138 binary odor labels per molecule). `mol_id` is the CSV row order. SMILES are RDKit-canonicalised without stereo (`canon_smiles`).
- **Names.** Primary name per molecule, in order of preference: the Leffingwell name, the PubChem title, the GoodScents name. Lowercased, whitespace collapsed. Database identifiers (CAS numbers, InChIKeys, SCHEMBL/NPC/DTXSID/CHEMBL ids, FEMA numbers, bare digits) are skipped and the next source is used. 4,963 molecules have a name; 20 do not and are dropped from every name-based feature set. IUPAC names (PubChem, else the Leffingwell/GoodScents IUPAC field) exist for 4,952 molecules, real CIDs for 4,955.
- **Prompt name (the string every model sees, also used for `letters_name` and for the name type).** The primary name with only stereo or isomer qualifiers stripped:
  1. Remove a trailing "(mixed isomers)" / "(isomers)" / ", mixed isomers", and a trailing CAS-style tail (`cas 123-45-6`, `(cas no. 123-45-6)`, or a bare trailing registry number).
  2. Remove a trailing `, (...)-` group (hyphen optional) only if the parenthesised content consists exclusively of stereo descriptors. After splitting on commas, spaces, hyphens, slashes and plus signs, every token must fully match: a locant with optional stereo letters (`2`, `3a`, `1r`, `4ar`, `3aalpha`, `2e`, `3z`), or one of `r s e z d l dl rs cis trans alpha beta mixed isomer isomers`, optionally `alpha`/`beta` followed by `r s e z` (`alphaz`). Pure punctuation such as `+-`, `-`, `+/-`, `±` also counts. Real substituents are therefore kept: `benzene, (1-ethoxyethoxy)-`, `pyrazine, (2-methylpropyl)-`, `quinoline, (1,1-dimethylethyl)-`.
  3. Repeat 1-2 until nothing changes. Leading descriptors such as `(+-)-cashmeran` are not touched in the prompt name (they stay in the string the models see); they are ignored only when the name type is computed (see Name type). IUPAC strings are never changed.
  4. Collision rule: two distinct molecules must not share a prompt name unless their raw names were identical. Where stripping would merge two molecules (v2: the 12E/13E isomers of oxacyclohexadecen-2-one), the raw names are kept for those molecules.
  - v2 result: 98 of 4963 names change vs raw (v1 rule: 108); 11 prompt names differ from v1 (mostly real substituents v1 had wrongly stripped); 5 v1 name collisions (12 molecules) reduced to 1 after stripping and 0 after the collision rule; 42 molecules change name type vs v1 (all systematic to common; 29 of these come from the leading-stereo rule below, 13 from the prompt-name changes), giving 1,301 common and 3,662 systematic names. The prompt names are identical to the stage 1e names (asserted against `data/processed_v2/archive_1e/molecules.parquet`). Full log: `results/v2/name_changes.csv`, `logs/v2/s1e_names.log`.
- **Name type** (`common` / `systematic`) is computed from the **prompt name** after `strip_leading_stereo` (repeatedly drop a leading `(...)-` or `(...)` group, one parenthesis level, whose content is stereo-only by the same token rule as above; e.g. `(-)-menthyl lactate` is typed as `menthyl lactate`, `(2-methylpropyl)-benzene` is left alone). The typed string is then classified: `systematic` if it contains a digit or any of `( ) [ ] ,`, or if an alkyl word (`methyl ... allyl`, optionally prefixed `n- sec- tert- iso`) is followed later by a word ending in `ate oate ol al one ene ane ine ide ether`; otherwise `common`. The stored `name_type` uses this rule (`name_type_1e`, the stage 1e type, is kept as a column). Known limitations: nested parentheses and `(e)+(z)` style tails are kept. Two names whose stripped trailing qualifier carried a locant (`nonadienyl acetate, (2e,6z)-`, `pentamethylheptenone, (3z)-`) are left as stripped.

## B. Targets
- `pom`: the 256-d OpenPOM embedding (exp1 ensemble checkpoint, eval mode; `target_pom_exp1.npy`). `pom_exp2` is a robustness check only.
- `iso`: 32-d Isomap (`n_neighbors=15`, Jaccard metric) of the 138-label binary matrix. Y is never whitened.
- `labels`: the 138 binary labels; `lf113`: Leffingwell's own 113 labels (subset mask `lf113_mask`).
- Targets are fixed from stage 0 and are not recomputed in v2.

## C. Splits
All splits are group splits: groups are assigned whole to test, in a random group order (`numpy.random.RandomState(seed).permutation`), until test reaches 20% of the molecules; a group that would push test above 22% is skipped.
- **struct_s0..s4 (primary).** Groups = connected components of the graph on all 4,983 molecules with an edge when Morgan (radius 2, 2048 bits, canonical SMILES) Tanimoto >= 0.7. Seeds 0-4. No test molecule has a train neighbour at Tanimoto >= 0.7.
- **namefam_s0..s4 (kept for the record).** Graph over the 4,963 named molecules. Edge if Tanimoto >= 0.7 or if the cosine between names in the letters-only TF-IDF space is >= tau (char_wb 1-4-grams, `min_df=2`, `sublinear_tf=True`, fit on all prompt names, L2-normalised, before any SVD). tau = lowest value in {0.4, 0.5, 0.6, 0.7} whose largest component holds at most 10% of the molecules, else 0.7. v2: no tau qualified (largest component at 0.4/0.5/0.6/0.7: 4777, 4399, 3412, 1920), so tau = 0.7 by the fallback; at 0.7 the largest component has 1920 molecules (38.7%) and is always in train; about 993 test molecules per seed. Seeds 0-4, same `group_split`, N = 4,963. These columns are identical to the stage 1e split (asserted against `data/processed_v2/archive_1e/splits_namefam.parquet`). The v1 and v2 namefam test sets overlap with Jaccard 0.493, 0.498, 0.488, 0.524, 0.485 (seeds 0-4).
- **namefam20_s0..s19 (primary name-family set).** Same graph and tau (0.7), but a stable group split: each molecule position gets a fixed uniform draw `u` from `RandomState(seed).random_sample(N)`, a group's priority is the minimum `u` over its members, and groups are visited in ascending priority with the same greedy fill as `group_split` (stop at 20% test, skip a group that would push test above 22%). Seeds 0-19, all 20 splits are reported (none excluded, `namefam20_s0` included in the mean). Measured: mean pairwise Jaccard of the 20 test sets 0.478 (min 0.398, max 0.544, 190 pairs); the stable split changes little under the name edits (v1 vs v2 names test-set Jaccard, mean 0.997, min 0.987, against 0.508 for `group_split`). No test molecule has a train neighbour at Tanimoto >= 0.7 or name cosine >= 0.7 (`n_leak_tanimoto` and `n_leak_namecos` are 0 in `results/v2/s1d_splits20_report.json`).
- Secondary: `cluster_s0` (Butina, cutoff 0.6), `murcko_s0` (generic scaffolds, acyclic molecules as singletons), `random_s0`.
- **Layer selection uses struct_s0 only.**

## D. Features and extraction
- **Models** (local snapshots, `use_safetensors=True`, `trust_remote_code=False`, **float32**): `Qwen/Qwen2.5-1.5B` @ `8faed761d45a263340a0528343f099c05c9a4323` (base), `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (inst), and the random control `AutoModelForCausalLM.from_config(base config, dtype=torch.float32)` after `torch.manual_seed(0)` with the base tokenizer. Every parameter and buffer is asserted float32 before extraction. Compute on Apple MPS in float32; store float16. Stage 2 must assert that no value is inf or NaN after the float16 cast, and log the max |value| per layer.
- **Prompt.** `The smell of {prompt_name} is`. Plain text, no chat template, no special tokens beyond tokenizer defaults (Qwen2.5 adds no BOS). One molecule per forward pass, no padding, `output_hidden_states=True`; all 29 hidden-state entries (embeddings + 28 layers), hidden size 1,536.
- **Pooling.** `*_A`: hidden state at the last token (the token of " is"; layer 0 is constant). `*_A_mean`: mean over the tokens whose character range (tokenizer offset mapping) overlaps the prompt-name span; layer 0 is not constant here.
- Other runs: `base_B` (`{prompt_name}` alone, last token), `base_IUPAC`, `inst_IUPAC` (`The smell of {iupac} is`), `base_ID` (`The smell of compound CID {cid} is`). IUPAC and ID inputs do not depend on the name cleaning, so their v1 arrays are reused unchanged in v2.
- **Baselines.** `minilm_name`, `minilm_A`: `sentence-transformers/all-MiniLM-L12-v1` (revision `26ca81849568ce77f97b2f071cfef3995f2e6be7`), CPU, un-normalised, 384-d, on `{prompt_name}` and on the prompt. `chem_fp`: Morgan fingerprint (radius 2, 2048 bits, unstandardised 0/1) concatenated with the 217 RDKit 2D descriptors (`Descriptors.descList`); non-finite descriptors are stored as NaN. Per split, on the TRAIN rows only: NaN imputed with the train median of the column, then z-score with train mean/sd, clipped to +-10. `letters_name`, `letters_iupac`: char_wb 1-4-gram TF-IDF (`min_df=2`, `sublinear_tf=True`) fit on train strings, then `TruncatedSVD(512, random_state=0)` fit on train. The solver is the randomized one (deterministic given the seed). Sensitivity to the solver, measured with `src/s1f_letters_svd_check.py` (wproc k=256, struct_s0..s4, both targets, `letters_name` and `letters_iupac`, randomized vs `algorithm="arpack"`): max abs difference over top1, top5, rank_pct, nn_jaccard is 0.0020 (top1 0.0020, top5 0.0010, rank_pct 0.0000, nn_jaccard 0.0010). Table: `results/v2/s1f_letters_svd_check.md`.
- Layers for LLM runs: chosen per run and target on struct_s0 (section E). Final choices in v2: 

| run | pom (wproc top1) | iso (wproc nn_jaccard) |
|---|---|---|
| base_A | 8 | 11 |
| base_A_mean | 5 | 8 |
| base_B | 22 | 16 |
| base_ID | 2 | 22 |
| base_IUPAC | 8 | 12 |
| inst_A | 8 | 9 |
| inst_A_mean | 6 | 8 |
| inst_IUPAC | 8 | 11 |
| rand_A | 1 | 1 |
| rand_A_mean | 0 | 0 |


## E. Method: whitened Procrustes ("wproc") and centering
For each feature set, layer and split (everything fitted on TRAIN rows only):
1. Centre X on the train mean; PCA with `svd_solver="full"` (exact), k components (primary k = 256; if the feature has fewer than k dimensions, use all).
2. Whiten: divide each PC by its train std + 1e-8.
3. Centre Y on the train mean of Y. Y is not whitened.
4. Procrustes with one global scale: `M = Xtr' Ytr`, `U S Vt = svd(M)`, `R = U Vt`, `s = sum(S) / sum(Xtr**2)`, prediction `Yhat = s * X R`.
5. **Centering at retrieval time.** The prediction is a centred prediction. It is compared with test targets centred by the **train mean of Y** (`Yte - mean(Ytr)`), never by the test mean. All cosine similarities in section F use these two centred quantities.
- Plain Procrustes (no whitening, stage 1 primary k: pom 256, iso 32) is only a comparison method.
- k sweep: pom {64, 128, 256, 512}, iso {32, 64, 256}.
- **Best layer** per run and target on struct_s0: pom = wproc top1 at k=256; iso = wproc `nn_jaccard` at k=256 (ties go to the lower layer). Stored in `results/v2/s1b_best_layers.json`; not re-picked on any other split (including namefam).

## F. Metrics (all on the test molecules of one split)
- Rank of each query: cosine similarity between its centred prediction and all centred test targets; rank of its own target, 1-based, ties count as half-ranks (mid-rank).
- `top1`, `top5`: share of queries with rank <= 1, <= 5. `chance1 = 1/n_test`. `rank_pct = mean((rank-1)/(n_test-1))` (0 is perfect, 0.5 is chance). `median_rank`. `dim_r`: mean over target dimensions of the Pearson r between prediction and truth.
- `nn_jaccard`: Jaccard similarity between the true 138-label set of the query and that of its top-1 retrieved test molecule (exact ties in similarity are broken at random with seed 0), averaged over queries. `nn_jaccard_chance`: mean Jaccard over 20,000 random ordered pairs of distinct test molecules (seed 0). `nn_jaccard_oracle`: mean over queries of the best Jaccard to any other test molecule.
- `miss_overlap`: mean `nn_jaccard` over the queries with rank > 1. `top5_overlap`: mean Jaccard to the 5 nearest retrieved molecules.
- Name-type subsets (`common`, `systematic`, by prompt-name type): metrics over the test queries of that type, ranking still among all test molecules.
- Label probe: multi-output ridge from the whitened PCA-256 block to the 138 labels (alpha from a 10% inner validation slice of train, `logspace(-1, 5, 7)`; permutation seed 0), `auroc138` = macro rank-based AUROC over labels with >= 5 positives in both train and test; `auroc_lf113` the same on the Leffingwell subset with its 113 labels.

## G. Added value
- Blocks: each feature set's train-fit PCA-256, whitened, concatenated column-wise (LLM blocks use that run's struct_s0-best pom layer). Ridge with alpha chosen on a 10% inner validation slice of train. Bases: `letters_name` (added blocks: `base_A`, `base_A_mean`, `inst_A`, `rand_A`, `rand_A_mean`, `minilm_name`) and `chem_fp` (added: `base_A`, `base_A_mean`, `letters_name`, `minilm_name`); each base is also fitted alone through the same pipeline on the same molecules (`@named`).
- Outputs per combination: pom (top1, top5, rank_pct, nn_jaccard, dim_r), iso, `auroc138`, `auroc_lf113`; paired deltas (combination minus base alone, same molecules and split) with a per-split paired bootstrap 95% CI over test molecules (1,000 resamples, seed 0; AUROC resamples recompute macro AUROC over labels with at least one positive and one negative). Trained-minus-random: the same combination with `rand_*` blocks.

## H. Reporting
- **Primary: mean +- sd (ddof=1) over struct_s1..s4** (s0 is the layer-selection split), and over all 20 splits of namefam20 (layers are not re-picked on namefam). The 5-split struct mean (s0..s4) is reported alongside; namefam_s1..s4 are kept for the record. Delta counts: splits with delta > 0 out of 4, with out of 5 in brackets.
- **Reporting rule for contrasts (A minus B): both CIs must agree.** `src/s1f_stats.py` `paired_delta` computes (1) a hierarchical CI (hier CI): resample splits, then test queries within each resampled split, 95% interval of the mean A minus B; (2) a molecule CI (mol CI): the 95% interval of the across-split mean with splits fixed and queries resampled within each split; and (3) a molecule-cluster CI: pool the paired per-query deltas of all requested splits (after the subset filter), give each unique mol_id a multinomial weight per draw (n_unique draws, equal probability), and take the 95% interval of the mean over splits of each split's weighted mean delta (a split with zero total weight is skipped in that draw). All bootstraps use B = 2000 and seed 0. The verdict is `A better` or `B better` only if the hier CI and the cluster CI both exclude 0 on the same side (for rank_pct lower is better); otherwise `no reliable difference`. The old sign-count rule (mean > 0 and at least 3 of 4 splits) is no longer used. Output: `results/v2/s1f_conclusions.md` (generated by `src/s1f_report.py`).
  Verdicts require two 95% percentile bootstrap intervals to exclude zero: a split-then-query bootstrap and a molecule-cluster bootstrap that resamples molecules shared across overlapping splits with fitted models held fixed. Intervals are per contrast, not adjusted for the number of contrasts, and conditional on this molecule set.
  On overlapping split sets (namefam20) the hier CI and mol CI columns are not valid on their own; cite only the verdict column. Ranks are conditional on each split's candidate set of test molecules.
- **Overlap of struct splits.** The fraction of each split's test molecules that are also in the struct_s0 test set: struct_s1 0.236, struct_s2 0.168, struct_s3 0.195, struct_s4 0.237.
- Single-split secondary results (cluster, murcko, random) are reported without sd.
- A v1-vs-v2 change is flagged if |delta| > 0.01 (top1, top5, nn_jaccard) or > 0.003 (rank_pct).

## I. Controls
- **Shuffled control:** permute the train rows of Y (seed 0) before fitting Procrustes (k = 256 and 512), evaluate against the true test Y. Run for every non-LLM feature set and for each LLM run at its best layers.
- **Random-init model** (`rand_A`, `rand_A_mean`): same architecture, tokenizer and prompt, untrained, fp32; the "does it need training" control.
- **Spelling control:** `letters_name` (and `letters_iupac`); added-value tests of LLM blocks are always against `letters_name` and `chem_fp`.
- **Structure control:** `chem_fp`. Retrieval chance and label-overlap floors: `chance1`, `rank_pct = 0.5`, `nn_jaccard_chance`, `nn_jaccard_oracle`.

## J. Software and determinism
`.venv-llm` (Python 3.12, torch with MPS, transformers 5.x, scikit-learn, scipy, pandas, pyarrow, rdkit). `HF_HOME=data/hf_cache`, local snapshots only. Run `python -I`. Unit tests: `src/s1_procrustes.py` (Procrustes recovery), `src/test_s1b_auroc.py` (vectorised AUROC vs sklearn), `src/test_s1e.py` (fp32 assert, name-cleaning cases, `sub_fs` composition, train-median imputation), `src/test_s1f.py` (strict reads, leading-stereo name type, stable split, hierarchical and molecule-cluster bootstrap).

## K. Stage 2 (scaling ladder)
Question: do frozen hidden states of Qwen2.5 base models align with pom and iso beyond the name-spelling shortcut as the model grows. Only the `_mean` feature (mean over the name tokens of "The smell of {prompt_name} is", same as `base_A_mean`) is extracted; base models only.

- **Registry** (`src/common_s2.py` `RUNS`; ladder models in bold). Repos are local snapshots at the pinned revs; random controls use the same config with seed 0.

  | run | repo @ rev | backend / dtype | init |
  |---|---|---|---|
  | **`q0p5b_mean`** | Qwen/Qwen2.5-0.5B @ 060db6499f32faf8b98477b0a26969ef7d8b9987 | hf / fp32 | pretrained |
  | `q0p5b_rand_mean` | same | hf / fp32 | random, seed 0 |
  | **`base_A_mean`** | Qwen/Qwen2.5-1.5B @ 8faed761d45a263340a0528343f099c05c9a4323 | hf / fp32 | pretrained |
  | `rand_A_mean` | same | hf / fp32 | random, seed 0 |
  | `q1p5b_bf16_mean` | same | hf / bf16 | pretrained |
  | **`q3b_bf16_mean`** | Qwen/Qwen2.5-3B @ 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b | hf / bf16 | pretrained |
  | `q3b_rand_bf16_mean` | same | hf / bf16 | random, seed 0 |
  | `q1p5b_4bit_mean` | mlx-community/Qwen2.5-1.5B-4bit @ df5d0cfe2b3cab6481bc34dd4474be883bfec031 | mlx / 4-bit | pretrained |
  | `q3b_4bit_mean` | mlx-community/Qwen2.5-3B-4bit @ 76ae31041917ee0ef78284988aca339694acb7e9 | mlx / 4-bit | pretrained |
  | **`q7b_4bit_mean`** | mlx-community/Qwen2.5-7B-4bit @ fd815ff0a73b38d0fb29c00a57cca80fe778462c | mlx / 4-bit | pretrained |
  | **`q14b_4bit_mean`** | mlx-community/Qwen2.5-14B-4bit @ 0f1738aed0547c024ae7bde3e017c041a255789f | mlx / 4-bit | pretrained |
- **Precision rule.** 0.5B and 1.5B in fp32 (as stage 1). 3B in fp32 is about 12 GB and does not fit safely in 16 GB of memory, so 3B runs in bf16. 7B and 14B fit only at 4-bit. `q1p5b_bf16_mean`, `q1p5b_4bit_mean` and `q3b_4bit_mean` are bridge candidates, not ladder models.
- **Extractors.** `src/s2_extract.py` (torch, MPS): every parameter and buffer must have the registry dtype (the rotary `inv_freq` stays float32 by design); local snapshots only, `use_safetensors=True`, `trust_remote_code=False`. `src/s2_extract_mlx.py` (`.venv-mlx`, mlx_lm): hidden states follow the HF `output_hidden_states` convention for Qwen2 (entry 0 = embeddings, entry i = decoder layer i output, last entry = final norm applied to the last layer output), using the library's own layers, mask helper and norm. The activation dtype (the dtype of the quantised model's activations) is recorded in the meta json as `activation_dtype`, with the mlx and mlx_lm versions. Name span = tokens whose character range overlaps the name (same rule as `s1b_extract_mean.embed_mean`). A run whose files exist is skipped; a stage 1 file is never overwritten.
- **Layer rule.** Unchanged from stage 1: each run picks its layers on struct_s0 only, among all n_layers+1 hidden_states entries (embeddings included): pom by wproc k=256 top1, iso by wproc k=256 nn_jaccard; highest score wins, ties go to the lower layer. `rel_depth = layer / num_hidden_layers`. Stored in `results/v2/s2_best_layers.json`. Evaluation (`src/s2_eval.py`) is the stage 1 protocol (F and G) on any feature shape, on struct_s0..s4 and namefam20_s0..s19, restricted to named molecules.
- **Precision bridge rule** (decided before results; `src/s2_compare.py`, `results/v2/s2_precision.md`). Bridges: 1 `q1p5b_bf16_mean` vs `base_A_mean`; 2 `q1p5b_4bit_mean` vs `base_A_mean`; 3 `q3b_4bit_mean` vs `q3b_bf16_mean`. The candidate is evaluated at the reference's best layers. A bridge is EQUIVALENT only if, for pom top1, pom top5 and iso nn_jaccard on both tables (struct s1..s4 and namefam20 s0..s19), both the hierarchical and the molecule-cluster 95% CI of (candidate minus reference) lie inside [-0.02, +0.02]. A missing per-query file means pending, which is treated as not equivalent.
- **Stage 2 primary family** (fixed before results; `src/s2_report.py`, `results/v2/s2_conclusions.md`). Tables: struct_v2 = struct_s1..s4, namefam20 = namefam20_s0..s19. For each trained ladder model M (0.5B, 1.5B fp32, 3B bf16, 7B 4-bit, 14B 4-bit), target pom, metrics top1 and top5:
  - (a) M wproc vs `letters_name` wproc, common subset;
  - (d) `letters_name+M` vs `letters_name@named` (ridge), all;
  - (f) `letters_name+M` vs `letters_name+rand(M)` (ridge), all, only where `RUNS[M]["rand"]` is set (0.5B, 1.5B, 3B);
  - (h) M vs `base_A_mean` (wproc), all and common, for M other than 1.5B.
  The verdict rule is H (both CIs exclude 0 on the same side, nominal, not adjusted for multiplicity). Robustness: rerun the family with the struct_s0 test molecules removed from both sides, as in stage 1f. Exploratory: g (`chem_fp+M` vs `chem_fp@named`), a on all and systematic names, every iso result.
- **Exploratory marking.** If bridge 1 is NOT EQUIVALENT or pending, `q3b_bf16_mean` rows are exploratory. If bridge 2 or 3 is NOT EQUIVALENT or pending, every 4-bit ladder model (7B, 14B) is exploratory, and the bf16 GPU stage becomes the authority for those sizes. Verdicts are recomputed through `s2_compare` at report time, never read from the markdown. A model without a per-query file appears as pending, so the report is re-run later with no code change.
- **Storage.** `data/features_v2/<run>.npy`, float16, shape (N_named, n_layers+1, hidden), plus `<run>_mol_ids.npy` and `<run>_meta.json`. After the cast the array is asserted free of inf and NaN and max|value| per layer is logged (meta `max_abs_per_layer`). If the cast overflows, the run is stored as float32 instead and `stored_dtype` in the meta json records it. Per-query outputs: `results/v2/s2/<run>[@tag]_perquery.parquet` and `_bases_perquery.parquet`.
- **Tests.** `src/test_s2.py` (registry, fp16 check, name span, extractor reproduces `base_A_mean`, stage 1 reproduction, bridge rule, report build) and `src/test_s2_mlx.py`.
- **Run sequence and environment.** `scripts/s2_ladder.sh` is the complete stage 2 sequence in run order (extraction, evals, bridges, `s2_compare.py`, `s2_report.py`, and a commented-out 14B block). The `.venv-mlx` environment is pinned in `requirements-mlx.txt`. The MLX extractor stops at once on a non-finite float32 hidden state, retries in float32 only on a float16 overflow (the float16 temp file is released and deleted before the float32 file is allocated, so its disk space is free during the retry), and refuses to start without enough free disk.
