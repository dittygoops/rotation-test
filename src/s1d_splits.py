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

def group_split_stable(labels, seed, N):
    """Stable under small graph edits: each position gets a fixed uniform draw u (depends only on seed, N);
    a group's priority is min(u[members]); groups are visited in ascending priority with the same greedy fill
    as group_split (stop at 20% test, skip a group that would exceed 22%)."""
    TARGET, CAP = 0.20 * N, 0.22 * N
    labels = np.asarray(labels)
    u = np.random.RandomState(seed).random_sample(N)
    uniq, inv = np.unique(labels, return_inverse=True)
    prio = np.full(len(uniq), np.inf); np.minimum.at(prio, inv, u)
    size = np.bincount(inv, minlength=len(uniq))
    test_g = np.zeros(len(uniq), bool); n_test = 0
    for g in np.argsort(prio, kind="stable"):
        if n_test >= TARGET: break
        if n_test + size[g] > CAP: continue
        test_g[g] = True; n_test += size[g]
    return test_g[inv]

def name_cos(names):
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True).fit_transform(names)  # fit on ALL names, l2 norm
    C = (X @ X.T).toarray(); np.fill_diagonal(C, 0)
    return C

def jac(a, b):
    return float((a & b).sum() / (a | b).sum())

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
    C = name_cos(names)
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
    # compare against the stage 1e archive, column by column on the mol_id index
    old = pd.read_parquet(f"{PROC}/archive_1e/splits_namefam.parquet").set_index("mol_id")
    for c in sdf.columns:
        assert sdf[c].equals(old.loc[sdf.index, c]), f"{c} differs from archive_1e"
    assert list(old.columns) == list(sdf.columns) and len(old) == len(sdf)
    sdf.reset_index().to_parquet(guard_write(OUT), index=False)
    rep["runtime_s"] = time.time() - t0
    json.dump(rep, open(guard_write(f"{RES}/s1d_splits_report.json"), "w"), indent=1)

    # namefam20: 20 seeds, stable split, same graph and same tau
    rep20 = dict(chosen_tau=tau, same_tau_as_namefam=True, seeds={})
    assert tau == rep["chosen_tau"]
    sdf20 = pd.DataFrame(index=pd.Index(m.index.values, name="mol_id"))
    tests = []
    for s in range(20):
        test = group_split_stable(lab, s, N); tests.append(test)
        col = pd.Series(np.nan, index=m.index, dtype=object)
        col.loc[ids] = np.where(test, "test", "train")
        sdf20[f"namefam20_s{s}"] = col.values
        mt = max_cos(test)
        mxT = T[np.ix_(np.where(test)[0], np.where(~test)[0])].max(1)
        rep20["seeds"][f"namefam20_s{s}"] = dict(
            n_test=int(test.sum()), n_train=int((~test).sum()),
            max_tanimoto_test_to_train=float(mxT.max()), max_namecos_test_to_train=float(mt.max()),
            n_leak_tanimoto=int((mxT >= 0.7).sum()), n_leak_namecos=int((mt >= tau).sum()),
            frac_common_test=float((nt[test] == "common").mean()), frac_common_train=float((nt[~test] == "common").mean()))
        assert (mxT >= 0.7).sum() == 0 and (mt >= tau).sum() == 0, f"leak in namefam20_s{s}"
        lg.info(f"namefam20_s{s}: " + json.dumps(rep20["seeds"][f"namefam20_s{s}"]))
    pj = [jac(tests[i], tests[j]) for i in range(20) for j in range(i + 1, 20)]
    rep20["mean_pairwise_test_jaccard"] = float(np.mean(pj))
    # stability check: rebuild the graph with v1 prompt names (structure edges unchanged), same tau and seeds
    names1 = m.loc[ids, "prompt_name_v1"].tolist()
    C1 = name_cos(names1)
    _, lab1 = connected_components(coo_matrix(A_struct | (C1 >= tau)), directed=False)
    rep20["v1_name_graph_n_components"] = int(lab1.max() + 1); rep20["v2_name_graph_n_components"] = int(lab.max() + 1)
    js = [jac(tests[s], group_split_stable(lab1, s, N)) for s in range(20)]
    jo = [jac(group_split(lab, s, N), group_split(lab1, s, N)) for s in range(20)]
    rep20["stability_v1_vs_v2_names"] = dict(stable_per_seed=js, stable_mean=float(np.mean(js)),
                                             old_group_split_per_seed=jo, old_group_split_mean=float(np.mean(jo)))
    lg.info(f"stability v1 vs v2 names: stable mean {np.mean(js):.3f} (min {min(js):.3f}), old mean {np.mean(jo):.3f}; "
            f"pairwise Jaccard across seeds {np.mean(pj):.3f}")
    sdf20.reset_index().to_parquet(guard_write(f"{PROC}/splits_namefam20.parquet"), index=False)
    json.dump(rep20, open(guard_write(f"{RES}/s1d_splits20_report.json"), "w"), indent=1)
    lg.info(f"wrote {OUT}; chosen tau {tau}; {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
