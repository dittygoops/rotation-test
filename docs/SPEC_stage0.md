# Stage 0 spec: build the molecule table, targets and splits

Project root: the repository root (call it ROOT).
Python env: `ROOT/.venv-pom` (Python 3.11, torch 2.2.1, dgl 2.1.0, deepchem 2.8.0, openpom installed editable, rdkit, pandas, scikit-learn, numpy<2). Install any extra pure-Python packages with `uv pip install` into that env (e.g. `pyarrow`, `requests`, `matplotlib`). Do **not** upgrade torch, dgl or numpy.

## Safety rules (mandatory)
- `ROOT/data/raw/` holds downloaded, untrusted files. Never put scripts there and never run code from there. Scripts live in `ROOT/src/`.
- Run every script as `ROOT/.venv-pom/bin/python -I ROOT/src/<script>.py`. `-I` means the script dir is not on sys.path, so if you share helpers, put them in `ROOT/src/common.py` and do `sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))` at the top of each script.
- Load torch checkpoints only with `torch.load(..., weights_only=True)`. Never unpickle anything else.
- Network: only PubChem PUG REST (`https://pubchem.ncbi.nlm.nih.gov/rest/pug/...`) is allowed for new requests. Use User-Agent `rotation-test-research/0.1`, at most 4 requests per second, retry with backoff on 503/429, cache every response on disk (`ROOT/data/cache/pubchem/`) so reruns don't refetch. Send only SMILES strings and CIDs.
- Don't touch anything outside ROOT.

## Inputs (already downloaded)
- `ROOT/data/raw/openpom/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv`: columns `nonStereoSMILES`, `descriptors`, then 138 binary label columns (the label columns are every column after `descriptors`).
- `ROOT/data/raw/pyrfume/leffingwell/{molecules,behavior,stimuli}.csv`: molecules has `CID,MolecularWeight,IsomericSMILES,IUPACName,name`. Negative CIDs are Pyrfume placeholders, not real PubChem CIDs. behavior has `Stimulus` (equals CID) plus 113 binary descriptor columns.
- `ROOT/data/raw/pyrfume/goodscents/{molecules,behavior,stimuli}.csv`: molecules has the same columns (its `name` is often the IUPAC name). behavior has `Stimulus,Descriptors` (semicolon-separated words). stimuli maps `Stimulus` to `CID`.
- `ROOT/data/raw/pom_ckpt/exp1.pt`, `exp2.pt`: OpenPOM ensemble checkpoints (dict with `model_state_dict`). SHA256 of exp1 is 91182014cfa66dc673f7dd58fc77e3597ec345027f60d475abcc9dd18f6531f2.

## Outputs (all in `ROOT/data/processed/`)

### 1. `molecules.parquet`, one row per GS-LF molecule (4,983 rows, same order as the CSV)
Columns:
- `mol_id`: int 0..4982 (CSV row order)
- `smiles` (the CSV's nonStereoSMILES), `canon_smiles` (RDKit canonical, no stereo)
- `cid`: real PubChem CID (int) or null. Sources, in order: a positive CID from Leffingwell or GoodScents matched by canonical SMILES (compare RDKit canonical non-stereo SMILES of their `IsomericSMILES`), else a PubChem lookup by SMILES (`/compound/smiles/cids/JSON` via POST with form field `smiles`). Record `cid_source`.
- `name_lf`: Leffingwell `name`, if matched
- `name_gs`: GoodScents `name`, if matched
- `name_pubchem`: PubChem `Title` property (batch `/compound/cid/<comma list up to 100>/property/Title,IUPACName/JSON`)
- `iupac`: PubChem IUPACName, else Leffingwell/GoodScents IUPACName
- `name`: the primary name, chosen in order `name_lf`, then `name_pubchem`, then `name_gs`. Lowercase it, strip it, collapse whitespace. Record `name_source`.
- `name_type`: `common` or `systematic` (heuristic below). Also `iupac_type` for the iupac string.
- `labels`: the 138 binary labels from GS-LF, as a list of 0/1 (also save `label_names.json` with the 138 column names in order)
- `n_labels`: count of ones
- `in_lf`, `in_gs`: booleans
- `cluster_id`: structure cluster (see splits)
- `murcko`: Bemis-Murcko generic scaffold SMILES ("" for acyclic)

**Name-type heuristic:** `systematic` if the name contains a digit, or any of `( ) [ ] ,`, or matches the regex `\b(n-|sec-|tert-|iso)?(methyl|ethyl|propyl|butyl|pentyl|hexyl|heptyl|octyl|nonyl|decyl|undecyl|dodecyl|phenyl|benzyl|vinyl|allyl)\b` followed later in the name by a word ending in `ate|oate|ol|al|one|ene|ane|ine|ide|ether`. Otherwise `common`. Print 40 random names of each type to the log so a human can sanity-check them.

### 2. Targets
- `target_pom_exp1.npy`, `target_pom_exp2.npy`: float32 (4983, 256), the OpenPOM embedding (`embeddings` returned by `MPNNPOM.forward`, the 256-d layer) for every molecule, in eval mode.
  - Build the model with `openpom.models.mpnn_pom.MPNNPOMModel` using exactly these hyperparameters (copied from OpenPOM's `examples/ensemble_benchmark.ipynb`): `n_tasks=138, batch_size=128, learning_rate=0.001, class_imbalance_ratio=None, loss_aggr_type='sum', node_out_feats=100, edge_hidden_feats=75, edge_out_feats=100, num_step_message_passing=5, mpnn_residual=True, message_aggregator_type='sum', mode='classification', number_atom_features=GraphConvConstants.ATOM_FDIM, number_bond_features=GraphConvConstants.BOND_FDIM, n_classes=1, readout_type='set2set', num_step_set2set=3, num_layer_set2set=2, ffn_hidden_list=[392,392], ffn_embeddings=256, ffn_activation='relu', ffn_dropout_p=0.12, ffn_dropout_at_input_no_act=False, weight_decay=1e-5, self_loop=False, optimizer_name='adam'`. If `class_imbalance_ratio=None` is rejected, pass a list of 138 ones (it only affects the loss).
  - Featurize with `openpom.feat.graph_featurizer.GraphFeaturizer`. Load weights from the checkpoint's `model_state_dict` into the inner `nn.Module` with `strict=True`.
  - Sanity check: macro AUROC of the model's predicted probabilities against the 138 GS-LF labels over all molecules. Expect at least 0.85; log it. These checkpoints were trained on an 80% split of this same data, so this check isn't a held-out score.
- `target_labels_isomap32.npy`: float32 (4983, 32). Isomap (`sklearn.manifold.Isomap`, `n_neighbors=15`, `n_components=32`, `metric='jaccard'`) on the 138-label binary matrix (cast to bool). If any molecule has zero labels, give it a row of NaN and record it. If the Isomap graph is disconnected, raise n_neighbors in steps of 5 until it's connected, and log the value used.
- `labels138.npy`: uint8 (4983, 138).
- `lf113_labels.npy` + `lf113_label_names.json` + `lf113_mask.npy`: Leffingwell's own 113 labels, aligned to mol_id (rows not in Leffingwell are zeros, with mask False).

### 3. Splits: `splits.parquet`
Columns: `mol_id`, then one column per split with values `train`/`test`:
- `cluster_s0`..`cluster_s4`: **primary**. Butina clustering (`rdkit.ML.Cluster.Butina`) on Morgan fingerprints (radius 2, 2048 bits, from canon_smiles), with a Tanimoto **distance** cutoff of 0.6. Assign whole clusters to test until test reaches about 20% of molecules, in a random cluster order seeded by s (s = 0..4). Everything else goes to train.
- `murcko_s0`: secondary. Group by generic Murcko scaffold, with acyclic molecules each their own group, assigned like the cluster split with seed 0.
- `random_s0`: plain random 80/20, seed 0.

Also write `split_report.json` with, for each split:
- train and test sizes
- **leak check:** the fraction of test molecules whose maximum Tanimoto similarity to any train molecule is ≥ 0.7, plus the median of that maximum similarity
- the fraction of test molecules with `name_type == common`

### 4. Human agreement ceiling: `agreement.json`
For molecules present in both Leffingwell and GoodScents (matched through mol_id):
- **Shared vocabulary:** GoodScents descriptor words (split on `;`, strip, lowercase) that exactly equal a Leffingwell descriptor name. Report its size.
- Per shared descriptor, Cohen's kappa between the two sources, and the mean of these.
- Per-molecule Jaccard on the shared vocabulary, giving its mean and median.
- "AUROC ceiling": for each shared descriptor with at least 20 positives in both sources, the AUROC of using the GoodScents 0/1 label to predict the Leffingwell 0/1 label. Report the mean over descriptors, and the count used.

### 5. `coverage_report.md` (plain English, for a human)
- Counts:
  - molecules
  - matched to Leffingwell, GoodScents and each
  - with a real CID
  - with any name, broken down by name_source
  - common vs. systematic
  - with an IUPAC name
- Molecules with no name, which will be dropped from the LLM rungs: count and 10 examples.
- Cluster stats: number of clusters, size of the largest, number of singletons. The leak-check table per split.
- POM sanity AUROC for exp1 and exp2.
- Isomap n_neighbors used, plus any NaN rows.
- Agreement numbers.
- The 40+40 name samples.
- Anything surprising.

## Verification you must run and report back
1. `molecules.parquet` has 4,983 rows, unique mol_id, and labels matching the CSV exactly (spot check 20 rows).
2. Both POM sanity AUROCs logged. Embeddings have no NaN, and the shape is (4983, 256).
3. The leak check shows the cluster splits have a much smaller near-twin fraction than `random_s0`. If not, say so plainly; don't tune silently.
4. Report the PubChem request count, failures, and runtime.

Write the scripts as `ROOT/src/s0_build_molecules.py`, `s0_pom_targets.py`, `s0_label_targets.py`, `s0_splits.py`, `s0_agreement.py`, `s0_report.py` (or fewer files if simpler). Log to `ROOT/logs/`. Keep the code plain and readable, and comment non-obvious choices. When done, reply with a short summary: what was built, the key numbers from coverage_report.md, any deviations from this spec and why, and anything you couldn't do.
