"""MiniLM sentence embeddings and chem_fp baselines."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
lg = get_logger("s1_baselines")
m = load_mols()

# ---- chem_fp: Morgan r2 2048 bits + raw RDKit 2D descriptors (NaN/inf -> column median) ----
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
RDLogger.DisableLog("rdApp.*")
t0 = time.time()
bits, desc = [], []
for smi in m["canon_smiles"]:
    mol = Chem.MolFromSmiles(smi)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    bits.append(np.array(list(fp), dtype=np.float32))
    row = []
    for _, f in Descriptors.descList:
        try: row.append(float(f(mol)))
        except Exception: row.append(np.nan)
    desc.append(row)
bits = np.stack(bits); desc = np.array(desc, dtype=np.float64)
# v2: NaN/inf descriptors are kept as NaN here. They are imputed at evaluation time with the TRAIN-split median (s1_eval.chem_transform).
desc[~np.isfinite(desc)] = np.nan
desc[np.abs(desc) > 3e38] = np.nan   # not representable in float32
desc = desc.astype(np.float32)
nbad = int(np.isnan(desc).sum())
np.save(guard_write(f"{FEAT}/chem_fp.npy"), np.concatenate([bits, desc], 1))
np.save(guard_write(f"{FEAT}/chem_fp_mol_ids.npy"), m["mol_id"].values)
lg.info(f"chem_fp: shape {(len(m), 2048 + desc.shape[1])}, {desc.shape[1]} descriptors, {nbad} NaN/inf values left as NaN (train-median imputation at eval time), {time.time()-t0:.0f}s")

# ---- MiniLM (safetensors only) ----
from sentence_transformers import SentenceTransformer
rev = os.listdir(f"{ROOT}/data/hf_cache/hub/models--sentence-transformers--all-MiniLM-L12-v1/snapshots")[0]
lg.info(f"MiniLM revision {rev}")
st = SentenceTransformer(f"{ROOT}/data/hf_cache/hub/models--sentence-transformers--all-MiniLM-L12-v1/snapshots/{rev}",
                         device="cpu", trust_remote_code=False, model_kwargs={"use_safetensors": True})
ids = variant_ids(m, "named")
sub = m.set_index("mol_id").loc[ids]
for tag, texts in [("minilm_name", list(sub["prompt_name"])), ("minilm_A", [f"The smell of {x} is" for x in sub["prompt_name"]])]:
    E = st.encode(texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=False)
    np.save(guard_write(f"{FEAT}/{tag}.npy"), E.astype(np.float32)); np.save(guard_write(f"{FEAT}/{tag}_mol_ids.npy"), ids)
    lg.info(f"{tag}: {E.shape} nan={np.isnan(E).any()}")
