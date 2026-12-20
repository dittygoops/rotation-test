"""Stage 1c part 1: per-query results table. One row per (config, test molecule).
Usage: s1c_perquery.py --splits struct_s0,...   (writes per-split parts to PARTS)
       s1c_perquery.py --assemble               (concatenates the parts, writes results/s1c_perquery.parquet, runs the reproduction check)
Reuses the stage 1/1b helpers by import. Never writes to existing result files."""
import os, sys, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv = sys.argv; sys.argv = sys.argv[:1]     # s1b_eval parses argv at import time
import s1b_eval as s1b
sys.argv = _argv
import s1_eval as s1e
from common_s1 import *
from s1_procrustes import procrustes_fit
from sklearn.feature_extraction.text import TfidfVectorizer

for _n in ("s1_eval", "s1b_eval"):               # don't append to the old stage logs
    _lg = logging.getLogger(_n)
    for h in list(_lg.handlers): _lg.removeHandler(h)
lg = get_logger("s1c_perquery")

OUT = f"{RES}/s1c_perquery.parquet"
PARTS = os.environ.get("S1C_PARTS", f"{CACHE_V}/s1c_parts")
BEST = json.load(open(f"{RES}/s1b_best_layers.json"))
STRUCT = s1e.STRUCT
HEADLINE = ["rand_A", "rand_A_mean", "letters_name", "letters_iupac", "base_ID", "minilm_name", "minilm_A", "chem_fp",
            "base_A", "base_A_mean", "inst_A", "inst_A_mean", "base_B", "base_IUPAC", "inst_IUPAC"]
K512 = ["base_A_mean", "inst_A_mean", "letters_name", "chem_fp", "rand_A_mean"]
mols = s1e.mols

# ---------- Part 3: similarity of each test name to the train names (letters_name recipe, raw TF-IDF, L2-normalised) ----------
_NAMED = variant_ids(load_mols(), "named")
def letters_cos(split):
    """Returns (max cosine per named molecule, index into train list of the argmax, train mol_ids), only meaningful for test rows.
    Exact letters_name vectoriser (char_wb 1-4, min_df=2, sublinear_tf) fit on the train names of this split, before SVD."""
    tr = splits_tr(split)
    names = mols.loc[_NAMED, "prompt_name"].tolist()
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True)
    Xtr = tf.fit_transform([names[i] for i in np.where(tr)[0]])
    Xall = tf.transform(names)                 # TfidfVectorizer default norm='l2'
    C = (Xall @ Xtr.T).toarray()
    # a train molecule is not its own neighbour, but only test rows are used downstream
    j = C.argmax(1)
    return pd.Series(C.max(1), index=_NAMED), pd.Series(_NAMED[tr][j], index=_NAMED)

def splits_tr(split):
    return s1e.splits.loc[_NAMED, split].values == "train"

# ---------- per-query metrics (same ranks / tie-breaking as s1b.retrieval_metrics) ----------
def perquery(Yhat, Yte, J):
    Yhat = np.nan_to_num(Yhat); n = len(Yte)
    rank = s1e.retrieval(Yhat, Yte)
    a = Yhat / (np.linalg.norm(Yhat, axis=1, keepdims=True) + 1e-12)
    b = Yte / (np.linalg.norm(Yte, axis=1, keepdims=True) + 1e-12)
    sim = a @ b.T
    tied = sim == sim.max(1, keepdims=True)
    rnd = np.random.default_rng(0).random(sim.shape)
    nn = np.argmax(tied * rnd, axis=1)
    order = np.lexsort((-rnd, -sim), axis=-1)[:, :5]     # by sim desc, ties by the same random keys
    jac = J[np.arange(n), nn]
    jac5 = J[np.arange(n)[:, None], order].mean(1)
    return rank, nn, jac, jac5

def frame(fs_name, run, layer, target, split, k, method, ids_te, perq, cosmap):
    rank, nn, jac, jac5 = perq
    return pd.DataFrame(dict(feature_set=fs_name, run=run, layer=(-1 if layer is None else int(layer)), target=target, split=split,
                             k=int(k), method=method, mol_id=ids_te, name_type=mols.loc[ids_te, "name_type"].values,
                             rank=rank, top1_id=ids_te[nn], jac_nn=jac, jac_top5_mean=jac5,
                             max_letters_cos=cosmap.reindex(ids_te).values))

# ---------- main configs (wproc) ----------
def run_wproc(FSs, split, cosmap):
    frames = []; cache = {}
    for name in HEADLINE:
        fs = FSs[name]
        for tg in ("pom", "iso"):
            layer = BEST[name][f"wproc_{tg}"] if fs.kind == "llm" else None
            if (name, layer) not in cache:
                cache.clear() if len(cache) > 6 else None
                cache[(name, layer)] = s1b.pca_scores(fs, layer, split)
            S, tr = cache[(name, layer)]
            te = ~tr; ids = fs.ids
            J, chance, oracle = s1b.jaccard_info(ids, split, te)
            Y = s1b.T[tg][ids].astype(np.float64); ymu = Y[tr].mean(0); Ytr = Y[tr] - ymu; Yte = Y[te] - ymu
            ks = [256] + ([512] if (tg == "pom" and name in K512) else [])
            for kn in ks:
                k = min(kn, S.shape[1])
                Xa, Xb = s1b.whiten(S[tr][:, :k], S[te][:, :k])
                R, s = procrustes_fit(Xa, Ytr)
                frames.append(frame(name, name, layer, tg, split, k, "wproc", ids[te], perquery(s * Xb @ R, Yte, J), cosmap))
    return frames

# ---------- Part D configs (ridge_concat), same pipeline as s1b.run_added ----------
def run_ridge(FSs, split, cosmap):
    frames = []; cache = {}
    named_n = len(variant_ids(load_mols(), "named"))
    for base, add in s1b.COMBOS:
        ids = np.intersect1d(FSs[base].ids, FSs[add].ids)
        tag = "named" if len(ids) == named_n else "all"
        lay = lambda fs: BEST[fs.name]["wproc_pom"] if fs.kind == "llm" else None
        def blocks(*fss):
            zs = [s1b.block_Z(f, lay(f), split, ids) for f in fss]
            return np.concatenate([z for z, _ in zs], 1), zs[0][1]
        def fit(Z, tr, fsname, k):
            te = ~tr; J, _, _ = s1b.jaccard_info(ids, split, te)
            for tg in ("pom", "iso"):
                Y = s1b.T[tg][ids].astype(np.float64); ymu = Y[tr].mean(0)
                Yhat = s1b.ridge_alpha_fit(Z[tr], Y[tr] - ymu, Z[te])
                frames.append(frame(fsname, fsname, None, tg, split, k, "ridge_concat", ids[te], perquery(Yhat, Y[te] - ymu, J), cosmap))
        ck = (base, len(ids))
        if ck not in cache:
            Z, tr = blocks(FSs[base]); cache[ck] = 1
            fit(Z, tr, f"{base}@{tag}", s1b.PRIMARY_K)
        Z, tr = blocks(FSs[base], FSs[add])
        fit(Z, tr, f"{base}+{add}", 2 * s1b.PRIMARY_K)
        lg.info(f"[ridge {split}] {base}+{add} done")
    return frames

# ---------- assemble and reproduction check ----------
def assemble():
    miss = [s for s in STRUCT if not os.path.exists(f"{PARTS}/{s}.parquet")]
    assert not miss, f"missing part files: {miss}"
    df = pd.concat([pd.read_parquet(f"{PARTS}/{s}.parquet") for s in STRUCT], ignore_index=True)
    df.to_parquet(guard_write(OUT), index=False)
    lg.info(f"wrote {OUT}: {len(df)} rows, {df.groupby(['feature_set','layer','target','split','k','method']).ngroups} configs")
    ref = pd.read_csv(f"{RES}/s1b_results.csv")
    ref["layer"] = ref["layer"].fillna(-1).astype(int)
    ref = ref[ref.metric.isin(["top1", "top5", "nn_jaccard"]) & (ref.control == "none")]
    ref = ref.set_index(["feature_set", "layer", "target", "split", "k", "method", "metric"])["value"]
    g = df.groupby(["feature_set", "layer", "target", "split", "k", "method"])
    agg = pd.DataFrame({"top1": g["rank"].apply(lambda r: (r <= 1).mean()), "top5": g["rank"].apply(lambda r: (r <= 5).mean()),
                        "nn_jaccard": g["jac_nn"].apply(lambda v: float(np.mean(v.values.astype(np.float32))))})   # s1b averaged float32 values in float32
    agg64 = g["jac_nn"].apply(lambda v: float(np.mean(v.values.astype(np.float64))))
    worst, n, missing, worst64 = 0.0, 0, [], 0.0
    for key, row in agg.iterrows():
        for m in ("top1", "top5", "nn_jaccard"):
            kk = key + (m,)
            if kk not in ref.index: missing.append(kk); continue
            d = abs(row[m] - ref.loc[kk]); worst = max(worst, d); n += 1
            if m == "nn_jaccard": worst64 = max(worst64, abs(agg64.loc[key] - ref.loc[kk]))
            if d > 1e-9: lg.info(f"MISMATCH {kk}: mine {row[m]!r} s1b {ref.loc[kk]!r}")
    lg.info(f"REPRO CHECK: compared {n} values over {len(agg)} configs; max abs diff = {worst:.3e} (float64 averaging of nn_jaccard instead of s1b's float32 averaging: {worst64:.3e}); missing in s1b: {len(missing)} {missing[:5]}")
    return worst, missing

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=",".join(STRUCT)); ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args()
    os.makedirs(PARTS, exist_ok=True)
    if a.assemble:
        worst, missing = assemble(); print("MAXDIFF", worst, "missing", len(missing)); return
    FSs = s1b.build_fs()
    for split in a.splits.split(","):
        t0 = time.time()
        cos, _ = letters_cos(split)
        fr = run_wproc(FSs, split, cos); t1 = time.time()
        lg.info(f"[{split}] wproc configs {t1-t0:.0f}s")
        fr += run_ridge(FSs, split, cos)
        pd.concat(fr, ignore_index=True).to_parquet(f"{PARTS}/{split}.parquet", index=False)
        lg.info(f"[{split}] DONE total {time.time()-t0:.0f}s (wproc {t1-t0:.0f}s, ridge {time.time()-t1:.0f}s)")

if __name__ == "__main__":
    main()
