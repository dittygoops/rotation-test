"""Stage 0c: Isomap-32 target from the 138 labels, plus Leffingwell's own 113 labels aligned to mol_id."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np, pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.manifold import Isomap
from sklearn.neighbors import kneighbors_graph

lg = get_logger("s0_label_targets")
mol = pd.read_parquet(f"{PROC}/molecules.parquet")
Y = np.load(f"{PROC}/labels138.npy")
N = len(Y)

# ---- Isomap ----
# Molecules with no labels have an undefined Jaccard distance (0/0), so they are excluded from the fit and get NaN rows.
has = Y.sum(1) > 0
zero_ids = np.where(~has)[0]
lg.info(f"molecules with zero labels: {len(zero_ids)} -> NaN rows; ids {zero_ids.tolist()[:20]}")
Xb = Y[has].astype(bool)
k = 15
while True:
    G = kneighbors_graph(Xb, n_neighbors=k, metric="jaccard", mode="distance")
    ncomp, _ = connected_components(G, directed=False)  # sklearn's Isomap treats the kNN graph as undirected
    lg.info(f"n_neighbors={k}: {ncomp} connected component(s)")
    if ncomp == 1:
        break
    k += 5
iso = Isomap(n_neighbors=k, n_components=32, metric="jaccard")
Z = iso.fit_transform(Xb)
out = np.full((N, 32), np.nan, dtype=np.float32)
out[has] = Z.astype(np.float32)
np.save(f"{PROC}/target_labels_isomap32.npy", out)
lg.info(f"isomap32 saved {out.shape}; n_neighbors used = {k}; NaN rows = {int(np.isnan(out).any(1).sum())}; "
        f"reconstruction error {iso.reconstruction_error():.4f}; per-dim std first 5 {np.nanstd(out,0)[:5].round(3).tolist()}")
json.dump({"n_neighbors_used": k, "nan_rows": zero_ids.tolist()}, open(f"{PROC}/isomap_info.json", "w"))

# ---- Leffingwell 113 labels aligned to mol_id ----
beh = pd.read_csv(f"{RAW}/pyrfume/leffingwell/behavior.csv")
lf_names = [c for c in beh.columns if c != "Stimulus"]
assert len(lf_names) == 113
lf_mol = pd.read_csv(f"{RAW}/pyrfume/leffingwell/molecules.csv")
assert (lf_mol.CID.values == beh.Stimulus.values).all(), "LF molecules/behavior row order differs"
L = np.zeros((N, 113), dtype=np.uint8)
mask = np.zeros(N, dtype=bool)
for mid, row in zip(mol.mol_id, mol.lf_row):
    if pd.notna(row):
        L[mid] = beh.iloc[int(row)][lf_names].values.astype(np.uint8)
        mask[mid] = True
assert mask.sum() == mol.in_lf.sum()
np.save(f"{PROC}/lf113_labels.npy", L)
np.save(f"{PROC}/lf113_mask.npy", mask)
json.dump(lf_names, open(f"{PROC}/lf113_label_names.json", "w"))
lg.info(f"lf113: {L.shape}, rows with LF data {mask.sum()}, mean labels/row {L[mask].sum(1).mean():.2f}")
