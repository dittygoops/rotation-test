"""Stage 2 per-run evaluator: the frozen stage 1 retrieval protocol on an LLM feature file of any shape.
Usage: s2_eval.py RUN [--layers-from REF] [--tag TAG]    one run: layer choice on struct_s0, then wproc (pom, iso) and
                                                         ridge_concat letters_name+RUN, chem_fp+RUN on struct_s0..s4 and namefam20_s0..s19
       s2_eval.py --bases                                shared (non-LLM) rows: wproc letters_name, chem_fp and ridge letters_name@named, chem_fp@named
Outputs go under $S2_OUT (default results/v2): s2/<run>[@tag]_perquery.parquet, s2/_bases_perquery.parquet, s2_best_layers.json.
Stage 1 helpers are reused by import and never edited. n_layers comes from the array (shape[1] - 1), never from a meta file."""
import os, sys, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s1d_eval as s1d          # imports s1c_perquery (which hides argv from s1b_eval / s1_eval)
import s1c_perquery as pq
from common_s1 import *
from common_s2 import RUNS, feat_paths
from s1_procrustes import procrustes_fit

s1b, s1e = pq.s1b, pq.s1e
lg = get_logger("s2_eval")
NAMED = pq._NAMED
STRUCT = s1e.STRUCT
NF20 = [f"namefam20_s{i}" for i in range(20)]
SPLITS = STRUCT + NF20
SWEEP_SPLIT = "struct_s0"


def out_root():
    return os.environ.get("S2_OUT", RES)


def best_layer(scores):
    """Layer with the max score; ties go to the lower layer."""
    return max(scores, key=lambda l: (scores[l], -l))


def _restrict(fs):
    ids = np.intersect1d(fs.ids, NAMED)
    return fs if np.array_equal(ids, fs.ids) else s1e.sub_fs(fs, ids, fs.name)


def load_run_fs(run):
    """(FS restricted to named molecules, n_layers). `.layers` is set explicitly from the array shape."""
    npy, ids_p, _ = feat_paths(run)
    arr = np.load(npy, mmap_mode="r")
    assert arr.ndim == 3, arr.shape
    n_layers = int(arr.shape[1]) - 1
    fs = _restrict(s1e.FS(run, run, "llm", np.load(ids_p), arr=arr))
    fs.layers = list(range(n_layers + 1))          # after _restrict: sub_fs builds a new FS whose constructor resets layers to range(29)
    return fs, n_layers


def layer_sweep(fs, split=SWEEP_SPLIT):
    """wproc k=256 on one split for every layer in fs.layers: {"pom": {layer: top1}, "iso": {layer: nn_jaccard}} (same scores as s1b)."""
    out = {"pom": {}, "iso": {}}
    ids = fs.ids
    for layer in fs.layers:
        S, tr = s1b.pca_scores(fs, layer, split)
        te = ~tr
        ntype = s1b.mols.loc[ids, "name_type"].values[te]
        J, chance, oracle = s1b.jaccard_info(ids, split, te)
        k = min(s1b.PRIMARY_K, S.shape[1])
        Xa, Xb = s1b.whiten(S[tr][:, :k], S[te][:, :k])
        for tg, met in (("pom", "top1"), ("iso", "nn_jaccard")):
            Y = s1b.T[tg][ids].astype(np.float64); ymu = Y[tr].mean(0)
            R, s = procrustes_fit(Xa, Y[tr] - ymu)
            m = s1b.retrieval_metrics(s * Xb @ R, Y[te] - ymu, ntype, J, chance, oracle)
            out[tg][layer] = float(m[met])
        lg.info(f"[sweep {fs.name}] layer {layer}: pom top1 {out['pom'][layer]:.4f} iso nn_jaccard {out['iso'][layer]:.4f}")
    return out


def wproc_frames(fs, layers, split, cosmap):
    """wproc k=256 rows for pom and iso. layers = {"pom": L, "iso": L} (None for non-LLM sets)."""
    frames, cache = [], {}
    for tg in ("pom", "iso"):
        layer = layers[tg] if layers else None
        if layer not in cache:
            cache.clear(); cache[layer] = s1b.pca_scores(fs, layer, split)
        S, tr = cache[layer]
        te = ~tr; ids = fs.ids
        J, _, _ = s1b.jaccard_info(ids, split, te)
        Y = s1b.T[tg][ids].astype(np.float64); ymu = Y[tr].mean(0)
        k = min(s1b.PRIMARY_K, S.shape[1])
        Xa, Xb = s1b.whiten(S[tr][:, :k], S[te][:, :k])
        R, s = procrustes_fit(Xa, Y[tr] - ymu)
        frames.append(pq.frame(fs.name, fs.name, layer, tg, split, k, "wproc", ids[te], pq.perquery(s * Xb @ R, Y[te] - ymu, J), cosmap))
    return frames


def ridge_frames(FSs, base, add, layer_of, split, cosmap):
    """ridge_concat rows as s1c_perquery.run_ridge: Z = [block(base), block(add)] (each train-fit PCA-256, whitened), both targets.
    add=None gives the base alone, named `<base>@named`, k = 256. Otherwise `<base>+<add>`, k = 512."""
    fss = [FSs[base]] + ([FSs[add]] if add else [])
    ids = fss[0].ids
    for f in fss[1:]:
        ids = np.intersect1d(ids, f.ids)
    assert len(ids) == len(NAMED), f"ridge sets must cover all named molecules ({len(ids)} vs {len(NAMED)})"
    zs = [s1b.block_Z(f, layer_of(f), split, ids) for f in fss]
    Z, tr = np.concatenate([z for z, _ in zs], 1), zs[0][1]
    te = ~tr
    J, _, _ = s1b.jaccard_info(ids, split, te)
    name = f"{base}+{add}" if add else f"{base}@named"
    k = s1b.PRIMARY_K * len(fss)
    frames = []
    for tg in ("pom", "iso"):
        Y = s1b.T[tg][ids].astype(np.float64); ymu = Y[tr].mean(0)
        Yhat = s1b.ridge_alpha_fit(Z[tr], Y[tr] - ymu, Z[te])
        frames.append(pq.frame(name, name, None, tg, split, k, "ridge_concat", ids[te], pq.perquery(Yhat, Y[te] - ymu, J), cosmap))
    return frames


def base_sets():
    FSs = s1b.build_fs()
    return {n: _restrict(FSs[n]) for n in ("letters_name", "chem_fp")}


def merge_json(path, key, val):
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = guard_write(path + ".tmp")
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, path)                          # atomic replace; evals should still run sequentially (read-modify-write)


def write_parquet(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(guard_write(path), index=False)
    lg.info(f"wrote {path}: {len(df)} rows")


def add_rel_depth(df, n_layers):
    """rel_depth = layer / n_layers for LLM rows (layer >= 0); NaN for non-LLM rows (layer -1)."""
    df["rel_depth"] = np.where(df["layer"] >= 0, df["layer"] / n_layers, np.nan) if n_layers else np.nan
    return df


def run_bases():
    t0 = time.time()
    s1d.select_splitset("namefam20")
    B = base_sets()
    frames = []
    for split in SPLITS:
        cos, _ = pq.letters_cos(split)
        for n in B:
            frames += wproc_frames(B[n], None, split, cos)
            frames += ridge_frames(B, n, None, lambda f: None, split, cos)
        lg.info(f"[bases {split}] done, elapsed {time.time()-t0:.0f}s")
    df = add_rel_depth(pd.concat(frames, ignore_index=True), 0)
    write_parquet(df, f"{out_root()}/s2/_bases_perquery.parquet")
    lg.info(f"bases done in {time.time()-t0:.0f}s")


def read_layers_from(ref):
    p = f"{out_root()}/s2_best_layers.json"
    d = json.load(open(p)) if os.path.exists(p) else {}
    if ref in d:
        return d[ref]
    d1 = json.load(open(f"{RES}/s1b_best_layers.json"))     # stage 1 file for the stage 1 runs (read only)
    if ref in d1:
        return d1[ref]
    raise SystemExit(f"no best layers for {ref} in {p} or the stage 1 file")


def run_one(run, layers_from=None, tag=None):
    t0 = time.time()
    key = run + (f"@{tag}" if tag else "")
    s1d.select_splitset("namefam20")
    fs, n_layers = load_run_fs(run)
    if layers_from:
        b = read_layers_from(layers_from)
        layers = {"pom": int(b["wproc_pom"]), "iso": int(b["wproc_iso"])}
        assert max(layers.values()) <= n_layers, (layers, n_layers)
    else:
        sc = layer_sweep(fs)
        layers = {tg: best_layer(sc[tg]) for tg in ("pom", "iso")}
    lg.info(f"{key}: n_layers {n_layers}, layers {layers} ({time.time()-t0:.0f}s)")
    merge_json(f"{out_root()}/s2_best_layers.json", key, {"wproc_pom": layers["pom"], "wproc_iso": layers["iso"], "n_layers": n_layers})
    FSs = {run: fs, **base_sets()}
    layer_of = lambda f: layers["pom"] if f.kind == "llm" else None    # stage 1 ridge blocks use the wproc_pom layer for both targets
    frames = []
    for split in SPLITS:
        t1 = time.time()
        cos, _ = pq.letters_cos(split)
        frames += wproc_frames(fs, layers, split, cos)
        for base in ("letters_name", "chem_fp"):
            frames += ridge_frames(FSs, base, run, layer_of, split, cos)
        lg.info(f"[{key} {split}] {time.time()-t1:.0f}s, elapsed {time.time()-t0:.0f}s")
    df = add_rel_depth(pd.concat(frames, ignore_index=True), n_layers)
    write_parquet(df, f"{out_root()}/s2/{key}_perquery.parquet")
    lg.info(f"{key} done in {time.time()-t0:.0f}s")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", choices=sorted(RUNS))
    ap.add_argument("--layers-from", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--bases", action="store_true")
    a = ap.parse_args(argv)
    if a.bases:
        return run_bases()
    if not a.run:
        ap.error("RUN or --bases required")
    run_one(a.run, a.layers_from, a.tag)


if __name__ == "__main__":
    main()
