"""Stage 0d: Butina clusters, cluster/murcko/random splits, leak check."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
RDLogger.DisableLog("rdApp.*")

lg = get_logger("s0_splits")
mol = pd.read_parquet(f"{PROC}/molecules.parquet")
N = len(mol)
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in mol.canon_smiles]

# ---- Butina: flat lower-triangle list of Tanimoto DISTANCES, cutoff 0.6 ----
dists = []
for i in range(1, N):
    sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
    dists.extend(1.0 - np.asarray(sims))
clusters = Butina.ClusterData(dists, N, 0.6, isDistData=True)
cluster_id = np.full(N, -1)
for cid, members in enumerate(clusters):
    cluster_id[list(members)] = cid
assert (cluster_id >= 0).all()
sizes = np.array([len(c) for c in clusters])
lg.info(f"Butina clusters: {len(clusters)}, largest {sizes.max()}, singletons {(sizes == 1).sum()}, median size {np.median(sizes)}")
mol["cluster_id"] = cluster_id

# ---- twin groups: connected components of the graph with edges at Tanimoto >= 0.7 ----
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
er, ec = [], []
for i in range(1, N):
    sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
    js = np.where(sims >= 0.7)[0]
    er.extend([i] * len(js)); ec.extend(js.tolist())
adj = coo_matrix((np.ones(len(er)), (er, ec)), shape=(N, N))
ncomp, twin = connected_components(adj, directed=False)
tsz = np.bincount(twin)
lg.info(f"twin groups: {ncomp}, largest {tsz.max()}, singletons {(tsz == 1).sum()}")
mol["twin_group"] = twin
mol.to_parquet(f"{PROC}/molecules.parquet", index=False)

TARGET = 0.20 * N
CAP = 0.22 * N  # a group that would push test above 22% is skipped (a few giant clusters would otherwise overshoot a lot)


def group_split(group_ids, seed):
    """Assign whole groups to test in random group order until test ~ 20%; returns bool is_test."""
    groups = pd.Series(np.arange(N)).groupby(np.asarray(group_ids)).apply(list)
    order = np.random.RandomState(seed).permutation(len(groups))
    test = np.zeros(N, bool)
    n_test = 0
    for gi in order:
        if n_test >= TARGET:
            break
        mem = groups.iloc[gi]
        if n_test + len(mem) > CAP:
            continue
        test[mem] = True
        n_test += len(mem)
    return test


splits = {}
for s in range(5):
    splits[f"cluster_s{s}"] = group_split(cluster_id, s)
for s_ in range(5):
    splits[f"struct_s{s_}"] = group_split(twin, s_)
# Murcko: acyclic molecules (scaffold "") each get their own group
mk = [f"__acyclic_{i}" if sc == "" else sc for i, sc in enumerate(mol.murcko)]
splits["murcko_s0"] = group_split(mk, 0)
rt = np.zeros(N, bool)
rt[np.random.RandomState(0).permutation(N)[:int(round(0.2 * N))]] = True
splits["random_s0"] = rt

sdf = pd.DataFrame({"mol_id": mol.mol_id})
for k, v in splits.items():
    sdf[k] = np.where(v, "test", "train")
sdf.to_parquet(f"{PROC}/splits.parquet", index=False)

report = {}
for k, v in splits.items():
    tr, te = np.where(~v)[0], np.where(v)[0]
    trfps = [fps[i] for i in tr]
    mx = np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], trfps)) for i in te])
    nt = mol.name_type.values
    if k.startswith("struct_"):
        assert (mx >= 0.7).sum() == 0, f"{k}: near-twin leak"
    report[k] = dict(n_train=int(len(tr)), n_test=int(len(te)),
                     frac_test_maxsim_ge_0p7=float((mx >= 0.7).mean()), median_max_sim=float(np.median(mx)),
                     frac_test_common_of_all=float((nt[te] == "common").mean()),
                     frac_test_common_of_named=float((nt[te] == "common").sum() / max(1, pd.notna(nt[te]).sum())),
                     frac_train_common_of_named=float((nt[tr] == "common").sum() / max(1, pd.notna(nt[tr]).sum())))
    lg.info(f"{k}: " + json.dumps(report[k]))
report["_twin_groups"] = dict(n_groups=int(ncomp), largest=int(tsz.max()), singletons=int((tsz == 1).sum()))
report["_clusters"] = dict(n_clusters=len(clusters), largest=int(sizes.max()), singletons=int((sizes == 1).sum()))
json.dump(report, open(f"{PROC}/split_report.json", "w"), indent=1)
