"""Stage 1b evaluation: whitened Procrustes (Part A), new metrics (B), added-value tests (D), name-type subgroups (E).
Usage: s1b_eval.py [--phase main|added|all] [--splits a,b] [--only fs1,fs2]
Everything data-dependent (centering, TF-IDF/SVD, PCA, whitening, ridge) is fit on TRAIN rows only.
Best layers are chosen on struct_s0 only."""
import os, sys, time, json, argparse, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv = sys.argv; sys.argv = sys.argv[:1]   # s1_eval parses argv at import time; hide our args from it
import s1_eval as s1e                       # stage 1 helpers (feature registry, raw_X, retrieval, dim_r, ...)
sys.argv = _argv
from common_s1 import *
from s1_procrustes import procrustes_fit
from s1b_auroc import auroc_cols
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
warnings.filterwarnings("ignore")
lg = get_logger("s1b_eval")

ap = argparse.ArgumentParser()
ap.add_argument("--phase", default="all")
ap.add_argument("--splits", default="struct_s0,struct_s1,struct_s2,struct_s3,struct_s4,cluster_s0,murcko_s0,random_s0")
ap.add_argument("--only", default="")
args = ap.parse_args()

CSV = os.environ.get("S1B_CSV", f"{RES}/s1b_results.csv")
DONE = CSV.replace(".csv", "_done_units.txt")
BEST_JSON = os.environ.get("S1B_BEST", f"{RES}/s1b_best_layers.json")
COLS = s1e.COLS + ["ci_lo", "ci_hi"]
STRUCT = s1e.STRUCT
KS = {"pom": [64, 128, 256, 512], "iso": [32, 64, 256]}
PLAIN_K = {"pom": 256, "iso": 32}     # stage 1 primary k, the only k where plain Procrustes is recomputed
PRIMARY_K = 256                       # wproc primary k for both targets
MEAN_RUNS = ["base_A_mean", "inst_A_mean", "rand_A_mean"]
LLM_ALL = s1e.LLM_RUNS + MEAN_RUNS
OTHER = s1e.OTHER
mols, T, splits, L138, LF, LFM = s1e.mols, s1e.T, s1e.splits, s1e.L138, s1e.LF, s1e.LFM

# ---------------- feature registry ----------------
def build_fs():
    out = s1e.build_fs()
    for r in MEAN_RUNS:
        if os.path.exists(f"{FEAT}/{r}.npy") and os.path.exists(f"{FEAT}/{r}_mol_ids.npy"):
            out[r] = s1e.FS(r, r, "llm", np.load(f"{FEAT}/{r}_mol_ids.npy"), arr=np.load(f"{FEAT}/{r}.npy", mmap_mode="r"))
        else:
            lg.info(f"missing features for {r} (extraction not finished?)")
    return out

# ---------------- results store (same long format / resumable keying as stage 1) ----------------
existing, done_units = {}, set()
if os.path.exists(CSV):
    for r in pd.read_csv(CSV).to_dict("records"): existing[s1e.keyof(r)] = r["value"]
else:
    pd.DataFrame(columns=COLS).to_csv(guard_write(CSV), index=False)
if os.path.exists(DONE): done_units = set(open(DONE).read().split("\n"))

def flush(rows, unit):
    new = [r for r in rows if s1e.keyof(r) not in existing]
    if new:
        guard_write(CSV)
        pd.DataFrame(new, columns=COLS).to_csv(CSV, mode="a", header=False, index=False)
        for r in new: existing[s1e.keyof(r)] = r["value"]
    guard_write(DONE)
    with open(DONE, "a") as f: f.write(unit + "\n")
    done_units.add(unit)

def mkrow(fs_name, run, layer, target, split, k, method, control, metric, value, ntr, nte, ci=(np.nan, np.nan)):
    return dict(feature_set=fs_name, run=run, layer=(np.nan if layer is None else layer),
                rel_depth=(np.nan if layer is None else layer / 28), target=target, split=split, k=k, method=method,
                control=control, metric=metric, value=value, n_train=ntr, n_test=nte, ci_lo=ci[0], ci_hi=ci[1])

# ---------------- best layers (struct_s0 only) ----------------
def compute_best_layers():
    """Per LLM run, per protocol and target. wproc: pom top1 @k=256, iso nn_jaccard @k=256.
    plain: pom top1 @k=256, iso nn_jaccard @k=32 (its own primary k). All on struct_s0."""
    best = {}
    for run in LLM_ALL:
        best[run] = {}
        for method, spec in (("wproc", {"pom": ("top1", 256), "iso": ("nn_jaccard", 256)}),
                             ("procrustes", {"pom": ("top1", 256), "iso": ("nn_jaccard", 32)})):
            for tg, (met, k) in spec.items():
                sc = {key[2]: v for key, v in existing.items()
                      if key[0] == run and key[1] == run and key[3] == tg and key[4] == "struct_s0" and key[5] == k
                      and key[6] == method and key[7] == "none" and key[8] == met}
                if len(sc) == 29:   # only once every layer is in
                    best[run][f"{method}_{tg}"] = max(sc, key=lambda l: (sc[l], -l))
    return best

def save_best(best):
    json.dump(best, open(guard_write(BEST_JSON), "w"), indent=1)

# ---------------- metrics ----------------
_J_CACHE = {}
def jaccard_info(ids, split, te):
    """Pairwise Jaccard between the 138-label sets of the test molecules, plus chance and oracle means."""
    key = (split, hash(np.asarray(ids).tobytes()))
    if key not in _J_CACHE:
        L = L138[ids][te]
        inter = L @ L.T
        sz = L.sum(1)
        union = sz[:, None] + sz[None, :] - inter
        J = np.where(union > 0, inter / np.maximum(union, 1), 0.0)   # every molecule has >=1 label, so union>0 anyway
        n = len(L)
        rng = np.random.default_rng(0)
        i = rng.integers(0, n, 20000); j = (i + rng.integers(1, n, 20000)) % n   # ordered pairs of distinct molecules
        chance = float(J[i, j].mean())
        Jo = J.copy(); np.fill_diagonal(Jo, -1)
        oracle = float(Jo.max(1).mean())
        _J_CACHE[key] = (J, chance, oracle)
    return _J_CACHE[key]

def retrieval_metrics(Yhat, Yte, ntype, J, chance, oracle, per_query=False):
    """top1/top5/rank_pct/dim_r (+ nn_jaccard and name-type subgroup versions). Ties get half-ranks (stage 1 convention)."""
    Yhat = np.nan_to_num(Yhat)
    n = len(Yte)
    rank = s1e.retrieval(Yhat, Yte)
    a = Yhat / (np.linalg.norm(Yhat, axis=1, keepdims=True) + 1e-12)
    b = Yte / (np.linalg.norm(Yte, axis=1, keepdims=True) + 1e-12)
    sim = a @ b.T
    # top-1 retrieved test molecule; exact ties (e.g. all-zero prediction) broken at random, seed 0, so they score chance
    tied = sim == sim.max(1, keepdims=True)
    nn = np.argmax(tied * np.random.default_rng(0).random(sim.shape), axis=1)
    jac = J[np.arange(n), nn]
    hit1 = (rank <= 1).astype(float)
    m = {"top1": hit1.mean(), "top5": float((rank <= 5).mean()), "rank_pct": float(((rank - 1) / (n - 1)).mean()),
         "nn_jaccard": float(jac.mean()), "nn_jaccard_chance": chance, "nn_jaccard_oracle": oracle,
         "dim_r": s1e.dim_r(Yhat, Yte), "chance1": 1.0 / n}
    for t in ("common", "systematic"):
        sel = ntype == t
        if sel.sum() > 0:
            m[f"top1_{t}"] = float(hit1[sel].mean()); m[f"nn_jaccard_{t}"] = float(jac[sel].mean())
    m = {k: float(v) for k, v in m.items()}
    return (m, dict(hit1=hit1, jac=jac)) if per_query else m

# ---------------- PCA scores and whitening ----------------
def pca_scores(fs, layer, split, kmax=512):
    """Train-fit PCA scores for all rows of fs.ids (same recipe as stage 1)."""
    ids = fs.ids
    tr = (splits.loc[ids, split].values == "train")
    X = s1e.raw_X(fs, layer, tr)
    D = X.shape[1]; ntr = int(tr.sum())
    mu = X[tr].mean(0)
    pca = PCA(n_components=min(kmax, D, ntr - 1), svd_solver="full", random_state=0).fit(X[tr] - mu)
    S = pca.transform(X - mu).astype(np.float64)
    if not np.isfinite(S).all():   # constant feature (e.g. layer 0 at the shared last token): PCA gives NaN
        lg.info(f"DEGENERATE (non-finite PCA scores set to 0): {fs.name} layer {layer} {split}")
        S = np.nan_to_num(S)
    return S, tr

def whiten(A, B):
    """Divide each PC by its train std (+1e-8). Uses train rows only; no target information."""
    sd = A.std(0) + 1e-8
    return A / sd, B / sd

# ---------------- Part A/B/E: main unit ----------------
def process_main(fs, layer, split, shuffle):
    unit = f"main|{fs.name}|{layer}|{split}|{int(shuffle)}"
    if unit in done_units: return 0.0
    t0 = time.time()
    ids = fs.ids
    S, tr = pca_scores(fs, layer, split)
    te = ~tr; ntr, nte = int(tr.sum()), int(te.sum())
    D = S.shape[1]
    ntype = mols.loc[ids, "name_type"].values[te]
    J, chance, oracle = jaccard_info(ids, split, te)
    Str, Ste = S[tr], S[te]
    rows = []
    for tg in ("pom", "iso"):
        Y = T[tg][ids].astype(np.float64)
        ymu = Y[tr].mean(0); Ytr = Y[tr] - ymu; Yte = Y[te] - ymu   # Y is centered but NOT whitened
        def run_k(kn, method, control, perm=None):
            k = min(kn, D)       # k above the feature rank is clipped (e.g. MiniLM has 384 dims)
            Xa, Xb = Str[:, :k], Ste[:, :k]
            if method == "wproc": Xa, Xb = whiten(Xa, Xb)
            R, s = procrustes_fit(Xa, Ytr if perm is None else Ytr[perm])
            met = retrieval_metrics(s * Xb @ R, Yte, ntype, J, chance, oracle)
            for mn, v in met.items():
                rows.append(mkrow(fs.name, fs.run, layer, tg, split, k, method, control, mn, v, ntr, nte))
        if not shuffle:
            run_k(PLAIN_K[tg], "procrustes", "none")
            for kn in KS[tg]: run_k(kn, "wproc", "none")
        else:   # shuffled control: permute train rows of Y (seed 0), evaluate against the true test Y
            perm = np.random.default_rng(0).permutation(ntr)
            for kn in (256, 512): run_k(kn, "wproc", "shuffled", perm)
    flush(rows, unit)
    return time.time() - t0

def run_main(FSs, split, names):
    t0 = time.time(); nu = 0
    best = compute_best_layers()   # known from struct_s0 only; empty until struct_s0 has finished
    for name in names:
        if name not in FSs: continue
        fs = FSs[name]
        if fs.kind == "llm":
            b = best.get(name, {})
            if split in STRUCT: layers = fs.layers       # every layer on the struct splits
            elif len(b) < 4: lg.info(f"SKIP {name} {split}: best layers unknown"); continue
            else: layers = sorted(set(b.values()))        # cluster/murcko/random: best layers only
        else:
            layers = [None]
        for layer in layers:
            if process_main(fs, layer, split, shuffle=False): nu += 1
            if fs.kind != "llm" and split in STRUCT: process_main(fs, layer, split, shuffle=True)
    # shuffled control for LLM runs at their best layers (struct splits only); best layers need struct_s0 to be complete
    best = compute_best_layers(); save_best(best)
    for name in names:
        if name in FSs and FSs[name].kind == "llm" and split in STRUCT:
            for layer in sorted(set(best.get(name, {}).values())):
                process_main(FSs[name], layer, split, shuffle=True)
    lg.info(f"SPLITDONE main {split}: {time.time()-t0:.0f}s ({nu} units)")

# ---------------- Part D: concatenated whitened blocks ----------------
ALPHAS_D = np.logspace(-1, 5, 7)

def ridge_alpha_fit(Ztr, Ytr, Zte):
    """Ridge with alpha chosen on a 10% inner validation slice of train (MSE), then refit on all train."""
    perm = np.random.default_rng(0).permutation(len(Ztr)); nv = max(1, len(Ztr) // 10)
    va, fi = perm[:nv], perm[nv:]
    errs = [((Ridge(alpha=a).fit(Ztr[fi], Ytr[fi]).predict(Ztr[va]) - Ytr[va]) ** 2).mean() for a in ALPHAS_D]
    return Ridge(alpha=ALPHAS_D[int(np.argmin(errs))]).fit(Ztr, Ytr).predict(Zte)

def label_cols(ltr, lte, minpos=5):
    return (ltr.sum(0) >= minpos) & (lte.sum(0) >= minpos) & (len(lte) - lte.sum(0) >= 1)

def macro(P, L, cols):
    auc, _ = auroc_cols(P, L)
    return float(np.nanmean(np.where(cols, auc, np.nan)))

def block_Z(fs, layer, split, ids):
    """Train-fit PCA-256, whitened, for fs restricted to ids. Returns Z (all rows of ids) and train mask."""
    sub = s1e.sub_fs(fs, ids, fs.name) if len(ids) != len(fs.ids) or not np.array_equal(ids, fs.ids) else fs
    S, tr = pca_scores(sub, layer, split, kmax=PRIMARY_K)
    S = S[:, :PRIMARY_K]
    Str, _ = whiten(S[tr], S[tr])
    sd = S[tr].std(0) + 1e-8
    return S / sd, tr

def eval_concat(Z, ids, split, tr):
    """Fit ridge pipelines on the concatenated blocks. Returns metrics, per-query arrays, label predictions."""
    te = ~tr
    ntype = mols.loc[ids, "name_type"].values[te]
    J, chance, oracle = jaccard_info(ids, split, te)
    out = {"n": (int(tr.sum()), int(te.sum()))}
    for tg in ("pom", "iso"):
        Y = T[tg][ids].astype(np.float64); ymu = Y[tr].mean(0)
        Yhat = ridge_alpha_fit(Z[tr], Y[tr] - ymu, Z[te])
        out[tg], out[tg + "_pq"] = retrieval_metrics(Yhat, Y[te] - ymu, ntype, J, chance, oracle, per_query=True)
    Ltr, Lte = L138[ids][tr], L138[ids][te]
    P = ridge_alpha_fit(Z[tr], Ltr, Z[te])
    cols = label_cols(Ltr, Lte)
    out["P"], out["Lte"], out["cols"] = P, Lte, cols
    out["auroc138"], out["n_labels"] = macro(P, Lte, cols), int(cols.sum())
    mk = LFM[ids]; mtr, mte = mk[tr], mk[te]
    Ltr2, Lte2 = LF[ids][tr][mtr], LF[ids][te][mte]
    P2 = ridge_alpha_fit(Z[tr][mtr], Ltr2, Z[te][mte])
    cols2 = label_cols(Ltr2, Lte2)
    out["auroc_lf113"], out["n_labels_lf113"] = macro(P2, Lte2, cols2), int(cols2.sum())
    out["ntype"] = ntype
    return out

def boot_delta(A, B, n_boot=1000, seed=0):
    """Paired bootstrap over test molecules. A, B are dicts from eval_concat (combination, base alone), same test set.
    Returns {metric: (delta, lo, hi)} for top1, nn_jaccard, auroc138."""
    n = len(A["Lte"])
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    res = {}
    for name, key, field in (("top1", "pom_pq", "hit1"), ("nn_jaccard", "pom_pq", "jac")):
        a, b = A[key][field], B[key][field]
        d = a[idx].mean(1) - b[idx].mean(1)
        res[name] = (a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5]))
    res["auroc138"] = auroc_delta(A["P"], B["P"], A["Lte"], A["cols"], idx)
    return res

def auroc_delta(Pa, Pb, L, cols, idx):
    """delta macro AUROC with a bootstrap CI. Labels: `cols` (>=5 pos in train and test), and in each resample only those
    that still have >=1 positive and >=1 negative. Point estimate on the full test set."""
    point = macro(Pa, L, cols) - macro(Pb, L, cols)
    ds = []
    for ix in idx:
        La = L[ix]
        aa, va = auroc_cols(Pa[ix], La); ab, _ = auroc_cols(Pb[ix], La)
        ok = cols & va
        ds.append(np.nanmean(aa[ok]) - np.nanmean(ab[ok]))
    return (point, *np.percentile(ds, [2.5, 97.5]))

def subgroup_delta(A, B, sel, n_boot=1000, seed=0):
    """auroc138 delta restricted to test molecules `sel` (common or systematic). Labels need >=5 positives in the subgroup."""
    L = A["Lte"][sel]
    cols = (L.sum(0) >= 5) & (len(L) - L.sum(0) >= 1)
    idx = np.random.default_rng(seed).integers(0, len(L), (n_boot, len(L)))
    pa, pb = A["P"][sel], B["P"][sel]
    return macro(pa, L, cols), macro(pb, L, cols), auroc_delta(pa, pb, L, cols, idx), int(cols.sum())

COMBOS = ([("letters_name", a) for a in ["base_A", "base_A_mean", "inst_A", "rand_A", "rand_A_mean", "minilm_name"]] +
          [("chem_fp", a) for a in ["base_A", "base_A_mean", "letters_name", "minilm_name"]])
SUBGROUP_COMBOS = [("letters_name", "base_A"), ("letters_name", "base_A_mean")]

def run_added(FSs, best):
    t0 = time.time()
    for split in [x for x in STRUCT if x in args.splits.split(",")]:
        cache = {}   # alone-results per (base, n_ids) so the same base isn't refit for every combination
        for base, add in COMBOS:
            name = f"{base}+{add}"
            unit = f"added|{name}|{split}"
            if unit in done_units: continue
            if any(x not in FSs for x in (base, add)): lg.info(f"SKIP {name}: features missing"); continue
            ids = np.intersect1d(FSs[base].ids, FSs[add].ids)
            tag = "named" if len(ids) == len(variant_ids(load_mols(), "named")) else "all"
            lay = lambda fs: best[fs.name]["wproc_pom"] if fs.kind == "llm" else None
            def blocks(*fss): 
                zs = [block_Z(f, lay(f), split, ids) for f in fss]
                return np.concatenate([z for z, _ in zs], 1), zs[0][1]
            ck = (base, len(ids))
            if ck not in cache:
                Z, tr = blocks(FSs[base]); cache[ck] = eval_concat(Z, ids, split, tr)
            B = cache[ck]
            Z, tr = blocks(FSs[base], FSs[add]); A = eval_concat(Z, ids, split, tr)
            ntr, nte = A["n"]
            rows = []
            def emit(fsname, res, k):
                for tg in ("pom", "iso"):
                    for mn, v in res[tg].items(): rows.append(mkrow(fsname, fsname, None, tg, split, k, "ridge_concat", "none", mn, v, ntr, nte))
                for mn in ("auroc138", "n_labels", "auroc_lf113", "n_labels_lf113"):
                    rows.append(mkrow(fsname, fsname, None, "labels", split, k, "probe_concat", "none", mn, res[mn], ntr, nte))
            emit(name, A, 2 * PRIMARY_K)
            alone_name = f"{base}@{tag}"     # base alone on the same molecules as the combination
            emit(alone_name, B, PRIMARY_K)
            for mn, (d, lo, hi) in boot_delta(A, B).items():
                rows.append(mkrow(name, name, None, "delta", split, 2 * PRIMARY_K, "paired_delta", "none", f"delta_{mn}", d, ntr, nte, (lo, hi)))
            if (base, add) in SUBGROUP_COMBOS:
                for t in ("common", "systematic"):
                    sel = A["ntype"] == t
                    if sel.sum() < 20: continue
                    ca, cb, (d, lo, hi), nl = subgroup_delta(A, B, sel)
                    rows += [mkrow(name, name, None, "delta", split, 2 * PRIMARY_K, "paired_delta", "none", f"auroc138_{t}", ca, ntr, int(sel.sum())),
                             mkrow(alone_name, alone_name, None, "delta", split, PRIMARY_K, "paired_delta", "none", f"auroc138_{t}", cb, ntr, int(sel.sum())),
                             mkrow(name, name, None, "delta", split, 2 * PRIMARY_K, "paired_delta", "none", f"delta_auroc138_{t}", d, ntr, int(sel.sum()), (lo, hi)),
                             mkrow(name, name, None, "delta", split, 2 * PRIMARY_K, "paired_delta", "none", f"n_labels_{t}", nl, ntr, int(sel.sum()))]
            flush(rows, unit)
            lg.info(f"[added {split}] {name} done; elapsed {time.time()-t0:.0f}s")

def main():
    FSs = build_fs()
    names = args.only.split(",") if args.only else LLM_ALL + OTHER
    if args.phase in ("main", "all"):
        for split in args.splits.split(","):
            run_main(FSs, split, names)
    if args.phase in ("added", "all"):
        best = compute_best_layers(); save_best(best)
        lg.info(f"best layers used for blocks: { {r: b.get('wproc_pom') for r, b in best.items()} }")
        run_added(FSs, best)

if __name__ == "__main__":
    main()
