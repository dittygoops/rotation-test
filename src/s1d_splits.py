"""Stage 1d part 1: name-family + structure twin-free split.
Graph over the named molecules; edge if Tanimoto >= 0.7 (s0_splits fingerprints) or name cosine >= tau
(letters-only char_wb 1-4 TF-IDF, fit on all names, L2-normalised, before SVD). Components are kept whole by group_split.
Writes data/processed/splits_namefam.parquet and results/s1d_splits_report.{json,md}. Never touches splits.parquet.
NOTE: s0_splits.py runs (and overwrites splits.parquet) on import, so group_split is re-implemented here with identical logic."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
RDLogger.DisableLog("rdApp.*")
lg = get_logger("s1d_splits")
TAUS = [0.4, 0.5, 0.6, 0.7]
OUT = f"{PROC}/splits_namefam.parquet"

def group_split(group_ids, seed, N):
    """Same logic as s0_splits.group_split (test ~20%, cap 22%)."""
    TARGET, CAP = 0.20 * N, 0.22 * N
    groups = pd.Series(np.arange(N)).groupby(np.asarray(group_ids)).apply(list)
    order = np.random.RandomState(seed).permutation(len(groups))
    test = np.zeros(N, bool); n_test = 0
    for gi in order:
        if n_test >= TARGET: break
        mem = groups.iloc[gi]
        if n_test + len(mem) > CAP: continue
        test[mem] = True; n_test += len(mem)
    return test

def main():
    t0 = time.time()
    m = load_mols().set_index("mol_id")
    ids = variant_ids(load_mols(), "named"); N = len(ids)
    assert N == 4963
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(m.loc[i, "canon_smiles"])) for i in ids]
    T = np.stack([np.asarray(DataStructs.BulkTanimotoSimilarity(f, fps)) for f in fps])
    np.fill_diagonal(T, 0)
    names = m.loc[ids, "prompt_name"].tolist()
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True).fit_transform(names)  # fit on ALL names, l2 norm
    C = (X @ X.T).toarray(); np.fill_diagonal(C, 0)
    A_struct = T >= 0.7
    rng = np.random.default_rng(0)
    rep = {"taus": {}}
    comps = {}
    for tau in TAUS:
        nc, lab = connected_components(coo_matrix(A_struct | (C >= tau)), directed=False)
        sz = np.bincount(lab); comps[tau] = lab
        big = [g for g in range(nc) if sz[g] >= 2]
        pick = rng.choice(big, size=5, replace=False)
        ex = []
        for g in pick:
            mem = np.where(lab == g)[0]
            sel = rng.choice(mem, size=min(6, len(mem)), replace=False)
            ex.append(dict(size=int(sz[g]), names=[names[i] for i in sel]))
        rep["taus"][str(tau)] = dict(n_components=int(nc), largest=int(sz.max()), largest_pct=float(100 * sz.max() / N),
                                    singleton_pct=float(100 * (sz == 1).sum() / N), examples=ex)
        lg.info(f"tau {tau}: comps {nc} largest {sz.max()} ({100*sz.max()/N:.1f}%) singleton mols {100*(sz==1).sum()/N:.1f}%")
    ok = [t for t in TAUS if rep["taus"][str(t)]["largest"] <= 0.10 * N]
    tau = min(ok) if ok else 0.7
    rep["rule"] = "lowest tau with largest component <= 10% of molecules (<= 496); else 0.7"
    rep["chosen_tau"] = tau; rep["qualifying_taus"] = ok
    lab = comps[tau]
    sdf = pd.DataFrame(index=pd.Index(m.index.values, name="mol_id"))
    # struct comparison: max name cosine of struct-split test molecules (named) to train names, same all-names TF-IDF space
    S0 = pd.read_parquet(pread("splits.parquet")).set_index("mol_id")
    def max_cos(test):
        return C[np.ix_(np.where(test)[0], np.where(~test)[0])].max(1)
    nt = m.loc[ids, "name_type"].values
    rep["seeds"] = {}
    for s in range(5):
        test = group_split(lab, s, N)
        col = pd.Series(np.nan, index=m.index, dtype=object)
        col.loc[ids] = np.where(test, "test", "train")
        sdf[f"namefam_s{s}"] = col.values
        mt, mr = max_cos(test), None
        mxT = T[np.ix_(np.where(test)[0], np.where(~test)[0])].max(1)
        st = (S0.loc[ids, f"struct_s{s}"].values == "test")
        rep["seeds"][f"namefam_s{s}"] = dict(
            n_test=int(test.sum()), n_train=int((~test).sum()),
            frac_test_tanimoto_ge_0p7=float((mxT >= 0.7).mean()), frac_test_namecos_ge_tau=float((mt >= tau).mean()),
            max_tanimoto_test_to_train=float(mxT.max()), max_namecos_test_to_train=float(mt.max()),
            median_max_namecos=float(np.median(mt)), median_max_namecos_struct_same_seed=float(np.median(max_cos(st))),
            n_test_struct_named=int(st.sum()),
            frac_common_test=float((nt[test] == "common").mean()), frac_common_train=float((nt[~test] == "common").mean()))
        assert (mxT >= 0.7).sum() == 0 and (mt >= tau).sum() == 0, f"leak in namefam_s{s}"
        lg.info(f"namefam_s{s}: " + json.dumps(rep["seeds"][f"namefam_s{s}"]))
    sdf.reset_index().to_parquet(guard_write(OUT), index=False)
    rep["runtime_s"] = time.time() - t0
    json.dump(rep, open(guard_write(f"{RES}/s1d_splits_report.json"), "w"), indent=1)
    lg.info(f"wrote {OUT}; chosen tau {tau}; {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
