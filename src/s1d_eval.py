"""Stage 1d part 2: per-query results on the name-family twin-free splits (namefam_s0..s4).
Usage: s1d_eval.py [--splitset namefam|namefam20|namefam_v1] --splits namefam_s0,...   (writes per-split parts)   |   s1d_eval.py [--splitset ...] --assemble
Frozen protocol: wproc k=256 at the published struct_s0 best layers (results/s1b_best_layers.json); layers are NOT re-picked.
The namefam columns are loaded into the in-memory s1_eval.splits only. Everything is restricted to the named molecules."""
import os, sys, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s1c_perquery as pq
from common_s1 import *
import logging
for _n in ("s1c_perquery",):
    _l = logging.getLogger(_n)
    for h in list(_l.handlers): _l.removeHandler(h)
lg = get_logger("s1d_eval")
s1b, s1e = pq.s1b, pq.s1e
from s1_procrustes import procrustes_fit

# split set -> (split file, source columns, in-memory columns, output table, part directory)
SPLITSETS = {
    "namefam": (lambda: pread("splits_namefam.parquet"), [f"namefam_s{i}" for i in range(5)], [f"namefam_s{i}" for i in range(5)],
                "s1d_perquery.parquet", "s1d_parts"),
    "namefam20": (lambda: pread("splits_namefam20.parquet"), [f"namefam20_s{i}" for i in range(20)], [f"namefam20_s{i}" for i in range(20)],
                  "s1d20_perquery.parquet", "s1d20_parts"),
    # v1 split file (read only). Its columns are also called namefam_s*, so they are renamed in memory to keep the per-query
    # split column unambiguous next to the v2 namefam splits.
    "namefam_v1": (lambda: f"{PROC_V1}/splits_namefam.parquet", [f"namefam_s{i}" for i in range(5)], [f"namefam_v1_s{i}" for i in range(5)],
                   "s1d_v1splits_perquery.parquet", "s1d_v1splits_parts"),
}
NF = []; OUT = PARTS = None

def select_splitset(name):
    """Set the module globals NF/OUT/PARTS for a split set and load its columns into the in-memory s1e.splits table."""
    global NF, OUT, PARTS
    getp, src, mem, out, parts = SPLITSETS[name]
    nf = pd.read_parquet(getp()).set_index("mol_id")
    for c_src, c in zip(src, mem):
        s1e.splits[c] = nf[c_src].reindex(s1e.splits.index)      # in memory only (s1b.splits is the same object)
    assert s1b.splits is s1e.splits
    NF = list(mem); OUT = f"{RES}/{out}"; PARTS = f"{CACHE_V}/{parts}"
BEST = pq.BEST
FSETS = ["rand_A", "rand_A_mean", "base_A", "base_A_mean", "inst_A", "inst_A_mean", "letters_name", "letters_iupac",
         "minilm_name", "base_IUPAC", "chem_fp", "base_ID"]
SHUF = ["letters_name", "base_A_mean"]
NAMED = pq._NAMED

def restricted_fs():
    FSs = s1b.build_fs(); out = {}
    for n, fs in FSs.items():
        if n not in FSETS: continue
        ids = np.intersect1d(fs.ids, NAMED)
        out[n] = fs if np.array_equal(ids, fs.ids) else s1e.sub_fs(fs, ids, n)
        lg.info(f"{n}: {len(out[n].ids)} named molecules (of {len(NAMED)})")
    return out

def run_wproc(FSs, split, cosmap):
    frames = []; cache = {}
    for name in FSETS:
        fs = FSs[name]
        for tg in ("pom", "iso"):
            layer = BEST[name][f"wproc_{tg}"] if fs.kind == "llm" else None
            if (name, layer) not in cache:
                if len(cache) > 6: cache.clear()
                cache[(name, layer)] = s1b.pca_scores(fs, layer, split)
            S, tr = cache[(name, layer)]
            te = ~tr; ids = fs.ids
            J, _, _ = s1b.jaccard_info(ids, split, te)
            Y = s1b.T[tg][ids].astype(np.float64); ymu = Y[tr].mean(0); Ytr = Y[tr] - ymu; Yte = Y[te] - ymu
            k = min(256, S.shape[1])
            Xa, Xb = s1b.whiten(S[tr][:, :k], S[te][:, :k])
            R, s = procrustes_fit(Xa, Ytr)
            frames.append(pq.frame(name, name, layer, tg, split, k, "wproc", ids[te], pq.perquery(s * Xb @ R, Yte, J), cosmap))
            if name in SHUF:     # shuffled control: permute train rows of Y (seed 0), as in s1b
                perm = np.random.default_rng(0).permutation(int(tr.sum()))
                R2, s2 = procrustes_fit(Xa, Ytr[perm])
                frames.append(pq.frame(name, name, layer, tg, split, k, "wproc_shuffled", ids[te], pq.perquery(s2 * Xb @ R2, Yte, J), cosmap))
    return frames

def assemble():
    miss = [s for s in NF if not os.path.exists(f"{PARTS}/{s}.parquet")]
    assert not miss, f"missing part files: {miss}"
    df = pd.concat([pd.read_parquet(f"{PARTS}/{s}.parquet") for s in NF], ignore_index=True)
    df.to_parquet(guard_write(OUT), index=False)
    lg.info(f"wrote {OUT}: {len(df)} rows, {df.groupby(['feature_set','layer','target','split','k','method']).ngroups} configs")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", default=None); ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--splitset", choices=sorted(SPLITSETS), default="namefam")
    a = ap.parse_args(); select_splitset(a.splitset); os.makedirs(PARTS, exist_ok=True)
    if a.assemble: assemble(); return
    FSs = restricted_fs()
    s1b.COMBOS = [("letters_name", "base_A_mean"), ("letters_name", "rand_A_mean"), ("chem_fp", "base_A_mean")]
    for split in (a.splits.split(",") if a.splits else NF):
        t0 = time.time()
        cos, _ = pq.letters_cos(split)
        fr = run_wproc(FSs, split, cos); t1 = time.time()
        lg.info(f"[{split}] wproc {t1-t0:.0f}s")
        # ridge_concat needs rand_A_mean + base_A_mean, which are in FSETS-restricted dict
        fr += pq.run_ridge(FSs, split, cos)
        pd.concat(fr, ignore_index=True).to_parquet(f"{PARTS}/{split}.parquet", index=False)
        lg.info(f"[{split}] DONE {time.time()-t0:.0f}s (wproc {t1-t0:.0f}s, ridge {time.time()-t1:.0f}s)")

if __name__ == "__main__":
    main()
