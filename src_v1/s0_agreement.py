"""Stage 0e: human agreement ceiling between Leffingwell and GoodScents on molecules in both."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from sklearn.metrics import cohen_kappa_score, roc_auc_score
RDLogger.DisableLog("rdApp.*")

lg = get_logger("s0_agreement")
mol = pd.read_parquet(f"{PROC}/molecules.parquet")
L = np.load(f"{PROC}/lf113_labels.npy")
lf_names = json.load(open(f"{PROC}/lf113_label_names.json"))

gsm = pd.read_csv(f"{RAW}/pyrfume/goodscents/molecules.csv")
gsb = pd.read_csv(f"{RAW}/pyrfume/goodscents/behavior.csv")
gss = pd.read_csv(f"{RAW}/pyrfume/goodscents/stimuli.csv")
gsm["canon"] = gsm.IsomericSMILES.map(lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False))
gs_by_canon = gsm.drop_duplicates("canon").set_index("canon")  # same "first row wins" rule as s0_build_molecules
descs = {r.Stimulus: [w.strip().lower() for w in str(r.Descriptors).split(";") if w.strip()] for r in gsb.itertuples()}
stim_by_cid = gss.groupby("CID").Stimulus.apply(list)

both = mol[mol.in_lf & mol.in_gs]
lg.info(f"molecules in both LF and GS: {len(both)}")
gs_words, ok_ids, multi = [], [], 0
for r in both.itertuples():
    cid = int(gs_by_canon.loc[r.canon_smiles].CID)
    stims = stim_by_cid.get(cid, [])
    if not stims:
        continue
    multi += len(stims) > 1
    words = set(w for s in stims for w in descs.get(s, []))  # union if a CID has >1 stimulus
    gs_words.append(words); ok_ids.append(r.mol_id)
lg.info(f"with GS descriptors: {len(ok_ids)} (CIDs with >1 GS stimulus, unioned: {multi})")
ids = np.array(ok_ids)

shared = [n for n in lf_names if any(n in w for w in gs_words)]
lg.info(f"shared vocabulary (GS words exactly equal to an LF name, and used at least once on these molecules): {len(shared)}")
all_gs_words = set(w for ws in gs_words for w in ws)
shared_all = [n for n in lf_names if n in all_gs_words]
assert shared == shared_all
li = {n: i for i, n in enumerate(lf_names)}
A = L[ids][:, [li[n] for n in shared]].astype(int)                    # LF
B = np.array([[int(n in ws) for n in shared] for ws in gs_words])     # GS

kap = {}
for j, n in enumerate(shared):
    if A[:, j].std() == 0 or B[:, j].std() == 0:
        kap[n] = None  # kappa undefined if either rater is constant
    else:
        kap[n] = float(cohen_kappa_score(A[:, j], B[:, j]))
kv = [v for v in kap.values() if v is not None]
inter, union = (A & B).sum(1), (A | B).sum(1)
okm = union > 0
jac = inter[okm] / union[okm]

aucs = {}
for j, n in enumerate(shared):
    if A[:, j].sum() >= 20 and B[:, j].sum() >= 20:
        aucs[n] = float(roc_auc_score(A[:, j], B[:, j]))

res = dict(n_molecules_both=int(len(both)), n_with_gs_descriptors=int(len(ids)), shared_vocab_size=len(shared),
           shared_vocab=shared, kappa_per_descriptor=kap, mean_kappa=float(np.mean(kv)), n_kappa_defined=len(kv),
           median_kappa=float(np.median(kv)),
           jaccard_n_molecules=int(okm.sum()), jaccard_mean=float(jac.mean()), jaccard_median=float(np.median(jac)),
           n_molecules_empty_on_both_sides=int((~okm).sum()),
           auroc_ceiling_mean=float(np.mean(list(aucs.values()))), auroc_ceiling_n_descriptors=len(aucs), auroc_per_descriptor=aucs)
json.dump(res, open(f"{PROC}/agreement.json", "w"), indent=1)
lg.info(json.dumps({k: v for k, v in res.items() if not isinstance(v, (dict, list))}))
