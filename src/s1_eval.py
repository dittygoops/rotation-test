"""Stage 1 evaluation. Usage: s1_eval.py [--splits a,b,c] [--stage main|both] [--no-ridge-except fs1,fs2]
All preprocessing (centering, standardization, TF-IDF, SVD, PCA) is fit on TRAIN rows of each split only."""
import os, sys, time, argparse, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
from s1_procrustes import procrustes_fit
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV, Ridge
from scipy.stats import rankdata
warnings.filterwarnings("ignore")
lg = get_logger("s1_eval")

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="struct_s0,struct_s1,struct_s2,struct_s3,struct_s4,cluster_s0,murcko_s0,random_s0")
ap.add_argument("--only", default="")
ap.add_argument("--stage", default="main")
ap.add_argument("--ridge", default="all", help="'all' or comma list of feature sets that get ridge")
args = ap.parse_args()

CSV = os.environ.get("S1_CSV", f"{RES}/s1_results.csv")
DONE = CSV.replace(".csv", "_done_units.txt")
COLS = ["feature_set", "run", "layer", "rel_depth", "target", "split", "k", "method", "control", "metric", "value", "n_train", "n_test"]
LLM_RUNS = ["base_A", "base_B", "base_ID", "base_IUPAC", "inst_A", "inst_IUPAC", "rand_A"]
OTHER = ["minilm_name", "minilm_A", "chem_fp", "letters_name", "letters_iupac"]
STRUCT = [f"struct_s{i}" for i in range(5)]
KS = {"pom": [64, 256, 512], "iso": [32, 256], "pom_exp2": [64, 256, 512]}
MAINK = {"pom": 256, "iso": 32, "pom_exp2": 256}
CCA_COMPS = 50

mols = load_mols().set_index("mol_id")
T = load_targets()
splits = pd.read_parquet(pread("splits.parquet")).set_index("mol_id")
L138 = np.load(pread("labels138.npy")).astype(np.float32)
LF = np.load(pread("lf113_labels.npy")).astype(np.float32)
LFM = np.load(pread("lf113_mask.npy")).astype(bool)

# ---------- feature set registry ----------
class FS:
    def __init__(self, name, run, kind, ids, arr=None, strings=None):
        self.name, self.run, self.kind, self.ids, self.arr, self.strings = name, run, kind, ids, arr, strings
        self.layers = list(range(29)) if kind == "llm" else [None]

def build_fs():
    out = {}
    for r in LLM_RUNS:
        if not os.path.exists(f"{FEAT}/{r}.npy"): continue
        out[r] = FS(r, r, "llm", np.load(f"{FEAT}/{r}_mol_ids.npy"), arr=np.load(f"{FEAT}/{r}.npy", mmap_mode="r"))
    for r in ["minilm_name", "minilm_A"]:
        out[r] = FS(r, r, "dense", np.load(f"{FEAT}/{r}_mol_ids.npy"), arr=np.load(f"{FEAT}/{r}.npy"))
    out["chem_fp"] = FS("chem_fp", "chem_fp", "chem", np.load(f"{FEAT}/chem_fp_mol_ids.npy"), arr=np.load(f"{FEAT}/chem_fp.npy"))
    ids_n = variant_ids(load_mols(), "named"); ids_i = variant_ids(load_mols(), "iupac")
    out["letters_name"] = FS("letters_name", "letters_name", "letters", ids_n, strings=mols.loc[ids_n, "prompt_name"].tolist())
    out["letters_iupac"] = FS("letters_iupac", "letters_iupac", "letters", ids_i, strings=mols.loc[ids_i, "iupac"].tolist())
    return out

def sub_fs(fs, ids, name):
    """Restrict a feature set to the molecules in `ids` (the 'both' comparison). `ids` must all be in fs.ids.
    Composes correctly when fs is itself a subset: for LLM runs `.pos` always indexes the full on-disk array, so the new
    positions are fs.pos[pos] (v1 silently used positions relative to fs.ids against the full array when fs already had .pos)."""
    ids = np.asarray(ids)
    pos = pd.Series(np.arange(len(fs.ids)), index=fs.ids).loc[ids].values
    if fs.kind == "letters":
        return FS(name, fs.run, "letters", ids, strings=[fs.strings[i] for i in pos])
    if fs.kind == "llm":
        f = FS(name, fs.run, fs.kind, ids, arr=fs.arr)
        f.pos = fs.pos[pos] if hasattr(fs, "pos") else pos
        assert len(f.pos) == len(ids)
        return f
    return FS(name, fs.run, fs.kind, ids, arr=fs.arr[pos])

def chem_transform(arr, tr):
    """chem_fp recipe, everything fitted on the train rows `tr` of this split: Morgan bits unchanged (0/1, unstandardised);
    RDKit 2D descriptors: non-finite -> NaN, NaN imputed with the TRAIN median of that column (0 if the whole train column is NaN),
    z-scored with train mean/sd, clipped at +-10. (v1 imputed with all-molecule medians at feature-build time.)"""
    A = np.array(arr, dtype=np.float64)
    D = A[:, 2048:]
    D[~np.isfinite(D)] = np.nan
    med = np.nanmedian(D[tr], axis=0); med = np.where(np.isnan(med), 0.0, med)
    r, c = np.where(np.isnan(D)); D[r, c] = med[c]
    mu, sd = D[tr].mean(0), D[tr].std(0); sd[sd < 1e-8] = 1
    A[:, 2048:] = np.clip((D - mu) / sd, -10, 10)  # winsorise: one test molecule had |z|~9000 on Kappa3 and wrecked dim_r
    return A.astype(np.float32)

def raw_X(fs, layer, tr):
    """Raw feature matrix for all rows of fs.ids (float32); anything data-dependent is fit on train rows `tr`."""
    if fs.kind == "llm":
        pos = getattr(fs, "pos", slice(None))
        return np.asarray(fs.arr[:, layer, :][pos], dtype=np.float32)
    if fs.kind == "dense":
        return fs.arr.astype(np.float32)
    if fs.kind == "chem":
        return chem_transform(fs.arr, tr)
    if fs.kind == "letters":
        tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True)
        Xt = tf.fit_transform([fs.strings[i] for i in np.where(tr)[0]])
        svd = TruncatedSVD(512, random_state=0).fit(Xt)
        return svd.transform(tf.transform(fs.strings)).astype(np.float32)

# ---------- metrics ----------
def retrieval(Yhat, Yte):
    Yhat = np.nan_to_num(Yhat)
    a = Yhat / (np.linalg.norm(Yhat, axis=1, keepdims=True) + 1e-12)
    b = Yte / (np.linalg.norm(Yte, axis=1, keepdims=True) + 1e-12)
    sim = a @ b.T
    d = np.diag(sim)[:, None]
    # ties count half (mid-rank): a constant feature (e.g. layer 0 at the shared last token ' is') then scores chance, not 1.0
    rank = 1 + (sim > d).sum(1) + 0.5 * ((sim == d).sum(1) - 1)
    return rank

def dim_r(Yhat, Yte):
    a = Yhat - Yhat.mean(0); b = Yte - Yte.mean(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    r = (a * b).sum(0) / np.where(den > 0, den, np.nan)
    return float(np.nanmean(r))

def metrics(Yhat, Yte, ntype):
    rank = retrieval(Yhat, Yte)
    m = {"top1": float((rank <= 1).mean()), "top5": float((rank <= 5).mean()), "mean_rank": float(rank.mean()),
         "dim_r": dim_r(Yhat, Yte), "chance1": 1.0 / len(rank)}
    for t in ("common", "systematic"):
        sel = ntype == t
        if sel.sum() > 0:
            m[f"top1_{t}"] = float((rank[sel] <= 1).mean())
    return m

def cca(Xtr, Ytr, Xte, Yte, reg=1e-3):
    def prep(A, B):
        mu, sd = A.mean(0), A.std(0); sd[sd < 1e-12] = 1
        return (A - mu) / sd, (B - mu) / sd
    Xtr, Xte = prep(Xtr, Xte); Ytr, Yte = prep(Ytr, Yte)
    n = len(Xtr)
    def isqrt(C):
        w, V = np.linalg.eigh(C); return (V / np.sqrt(w)) @ V.T
    Cxx = Xtr.T @ Xtr / n + reg * np.eye(Xtr.shape[1]); Cyy = Ytr.T @ Ytr / n + reg * np.eye(Ytr.shape[1])
    Cxy = Xtr.T @ Ytr / n
    Sx, Sy = isqrt(Cxx), isqrt(Cyy)
    U, S, Vt = np.linalg.svd(Sx @ Cxy @ Sy)
    m = min(Xtr.shape[1], Ytr.shape[1])
    Wx, Wy = Sx @ U[:, :m], Sy @ Vt.T[:, :m]
    Zx, Zy = Xte @ Wx, Yte @ Wy
    Zx -= Zx.mean(0); Zy -= Zy.mean(0)
    r = (Zx * Zy).sum(0) / np.sqrt((Zx ** 2).sum(0) * (Zy ** 2).sum(0))
    return float((S[:m] ** 2).sum()), float((r ** 2).sum())

def auroc_macro(P, L, ltr, lte, minpos=5):
    pos_tr, pos_te = ltr.sum(0), lte.sum(0)
    ok = (pos_tr >= minpos) & (pos_te >= minpos) & (lte.shape[0] - pos_te >= 1)
    R = np.apply_along_axis(rankdata, 0, P[:, ok]); npos = pos_te[ok]; nneg = lte.shape[0] - npos
    auc = (np.where(lte[:, ok] > 0, R, 0).sum(0) - npos * (npos + 1) / 2) / (npos * nneg)
    return float(auc.mean()), int(ok.sum())

def probe(Xtr, Xte, Ltr, Lte):
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(Xtr)); nv = max(1, len(Xtr) // 10)
    va, fi = perm[:nv], perm[nv:]
    best, besta = np.inf, None
    for a in np.logspace(-1, 4, 6):
        e = ((Ridge(alpha=a).fit(Xtr[fi], Ltr[fi]).predict(Xtr[va]) - Ltr[va]) ** 2).mean()
        if e < best: best, besta = e, a
    P = Ridge(alpha=besta).fit(Xtr, Ltr).predict(Xte)
    return auroc_macro(P, None, Ltr, Lte)

# ---------- results store ----------
KEYC = [c for c in COLS if c not in ("value", "n_train", "n_test")]
def keyof(r):
    lay = r["layer"]; lay = -1 if lay is None or (isinstance(lay, float) and np.isnan(lay)) else int(lay)
    return (r["feature_set"], r["run"], lay, r["target"], r["split"], int(r["k"]), r["method"], r["control"], r["metric"])
existing = {}
if os.path.exists(CSV):
    df0 = pd.read_csv(CSV)
    for r in df0.to_dict("records"): existing[keyof(r)] = r["value"]
done_units = set(open(DONE).read().split("\n")) if os.path.exists(DONE) else set()

def flush(rows, unit):
    new = [r for r in rows if keyof(r) not in existing]
    if new:
        guard_write(CSV)
        if not os.path.exists(CSV): pd.DataFrame(columns=COLS).to_csv(CSV, index=False)
        pd.DataFrame(new, columns=COLS).to_csv(CSV, mode="a", header=False, index=False)
        for r in new: existing[keyof(r)] = r["value"]
    guard_write(DONE)
    with open(DONE, "a") as f: f.write(unit + "\n")
    done_units.add(unit)

def best_layers(run, split="struct_s0"):
    """Best layer by pom top1 (Procrustes, k=256, control none) on one split."""
    sc = {k[2]: v for k, v in existing.items() if k[1] == run and k[0] == run and k[3] == "pom" and k[4] == split and k[5] == 256
          and k[6] == "procrustes" and k[7] == "none" and k[8] == "top1"}
    return max(sc, key=sc.get) if sc else None

# ---------- the unit of work ----------
def process(fs, layer, split, do_probe, do_ridge, targets, shuffle, main_only):
    unit = f"{fs.name}|{layer}|{split}|{int(do_probe)}|{int(do_ridge)}|{','.join(targets)}|{int(shuffle)}|{int(main_only)}"
    if unit in done_units: return 0.0
    t0 = time.time()
    ids = fs.ids
    tr = (splits.loc[ids, split].values == "train"); te = ~tr
    ntr, nte = int(tr.sum()), int(te.sum())
    ntype = mols.loc[ids, "name_type"].values[te]
    X = raw_X(fs, layer, tr)
    D = X.shape[1]
    kmax = min(512, D, ntr - 1)
    mu = X[tr].mean(0)
    pca = PCA(n_components=min(kmax, D, ntr - 1), svd_solver="full", random_state=0).fit(X[tr] - mu)
    S = pca.transform(X - mu).astype(np.float64)
    if not np.isfinite(S).all():  # degenerate (constant) feature, e.g. layer 0 at the shared last token: PCA of a zero matrix gives NaN
        lg.info(f"DEGENERATE (non-finite PCA scores, set to 0): {fs.name} layer {layer} {split}")
        S = np.nan_to_num(S)
    Str, Ste = S[tr], S[te]
    rows = []
    rel = layer / 28 if layer is not None else np.nan
    def add(target, k, method, control, met):
        for mn, v in met.items():
            rows.append(dict(feature_set=fs.name, run=fs.run, layer=(np.nan if layer is None else layer), rel_depth=rel, target=target,
                             split=split, k=k, method=method, control=control, metric=mn, value=v, n_train=ntr, n_test=nte))
    for tg in targets:
        Y = T[tg][ids].astype(np.float64)
        ymu = Y[tr].mean(0); Ytr = Y[tr] - ymu; Yte = Y[te] - ymu
        ks = [MAINK[tg]] if main_only else KS[tg]
        for kn in ks:
            k = kn if kn < min(D, ntr) else min(D, ntr - 1)
            k = min(k, S.shape[1])
            Xa, Xb = Str[:, :k], Ste[:, :k]
            R, s = procrustes_fit(Xa, Ytr)
            met = metrics(s * Xb @ R, Yte, ntype)
            if kn == MAINK[tg] and tg in ("pom", "iso"):
                kc = min(CCA_COMPS, S.shape[1])
                yp = PCA(n_components=min(CCA_COMPS, Ytr.shape[1]), svd_solver="full", random_state=0).fit(Ytr)
                met["cca_train"], met["cca_heldout"] = cca(Str[:, :kc], yp.transform(Ytr), Ste[:, :kc], yp.transform(Yte))
            add(tg, k, "procrustes", "none", met)
            if do_ridge:
                rg = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Xa, Ytr)
                m2 = metrics(rg.predict(Xb), Yte, ntype); m2["ridge_alpha"] = float(rg.alpha_)
                add(tg, k, "ridge", "none", m2)
            if shuffle and kn == MAINK[tg] and tg in ("pom", "iso"):
                perm = np.random.default_rng(0).permutation(ntr)
                R, s = procrustes_fit(Xa, Ytr[perm])
                add(tg, k, "procrustes", "shuffled", metrics(s * Xb @ R, Yte, ntype))
    if do_probe:
        k = min(256, S.shape[1])
        a, n = probe(Str[:, :k], Ste[:, :k], L138[ids][tr], L138[ids][te])
        add("labels", k, "probe", "none", {"auroc138": a, "n_labels_auroc138": n})
        mk = LFM[ids]; mtr, mte = mk[tr], mk[te]
        a, n = probe(Str[mtr][:, :k], Ste[mte][:, :k], LF[ids][tr][mtr], LF[ids][te][mte])
        add("labels", k, "probe", "none", {"auroc_lf113": a, "n_labels_lf113": n})
    flush(rows, unit)
    return time.time() - t0

def main():
    FSs = build_fs()
    splits_to_run = args.splits.split(",")
    ridge_set = None if args.ridge == "all" else set(args.ridge.split(","))
    if args.stage == "main":
        for split in splits_to_run:
            ts = time.time(); nu = 0
            for name in (args.only.split(",") if args.only else LLM_RUNS + OTHER):
                if name not in FSs: lg.info(f"SKIP missing {name}"); continue
                fs = FSs[name]
                bl = best_layers(name) if fs.kind == "llm" else None
                for layer in fs.layers:
                    is_struct = split in STRUCT
                    do_probe = fs.kind != "llm" or is_struct or (layer == bl)
                    shuffle = fs.kind != "llm" or layer % 4 == 0
                    do_ridge = ridge_set is None or name in ridge_set
                    targets = ["pom", "iso"] + (["pom_exp2"] if split == "struct_s0" else [])
                    dt = process(fs, layer, split, do_probe, do_ridge, targets, shuffle, False)
                    if dt: nu += 1
                    if dt and nu % 10 == 0: lg.info(f"[{split}] {name} L{layer} unit {dt:.1f}s; elapsed {time.time()-ts:.0f}s")
            lg.info(f"SPLITDONE {split}: {time.time()-ts:.0f}s ({nu} units)")
    else:  # 'both': name vs iupac on the molecules that have both
        both = variant_ids(load_mols(), "named_iupac")
        lg.info(f"both-subset size {len(both)}")
        for split in STRUCT:
            for name in ["base_A", "base_IUPAC", "letters_name", "letters_iupac"]:
                fs = FSs[name]; f2 = sub_fs(fs, both, name + "@both")
                layers = [best_layers(name)] if fs.kind == "llm" else [None]
                for layer in layers:
                    dt = process(f2, layer, split, False, False, ["pom", "iso"], False, True)
                    if dt: lg.info(f"[both {split}] {name} L{layer} {dt:.1f}s")

if __name__ == "__main__":
    main()
