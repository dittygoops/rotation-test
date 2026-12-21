"""Stage 2 task 3: precision equivalence check. Candidate (lower precision) vs reference, wproc at the reference's best layers.
Rule: a bridge is EQUIVALENT only if, for pom top1, pom top5 and iso nn_jaccard on both tables, the hierarchical and the molecule-cluster
95% CI of (candidate minus reference) lie inside [-0.02, +0.02]. Run: .venv-llm/bin/python -I src/s2_compare.py"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from common_s1 import *
from common_s2 import RUNS, feat_paths
from s1f_stats import paired_delta

MARGIN = 0.02
TABLES = {"struct": [f"struct_s{i}" for i in range(1, 5)], "namefam20": [f"namefam20_s{i}" for i in range(20)]}
ROWS = (("pom", "top1"), ("pom", "top5"), ("iso", "nn_jaccard"))   # (target, metric); wproc only
OUT_MD = f"{RES}/s2_precision.md"


def equivalent(rows, margin=MARGIN):
    """True iff every row's lo, hi, lo_clu, hi_clu lie inside [-margin, margin]. Empty input raises (never vacuously True)."""
    if not rows:
        raise ValueError("no rows to judge")
    return all(-margin <= r[k] <= margin for r in rows for k in ("lo", "hi", "lo_clu", "hi_clu"))


def layer_cosine(a, b):
    """Mean over molecules of cos(a_i, b_i), per layer. a, b: (N, L, H), same molecules in the same order. float32, one layer at a time (mmap friendly)."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    out = np.empty(a.shape[1], dtype=np.float64)
    for l in range(a.shape[1]):
        x, y = np.asarray(a[:, l, :], dtype=np.float32), np.asarray(b[:, l, :], dtype=np.float32)
        den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        out[l] = float(np.mean((x * y).sum(1) / np.maximum(den, 1e-12)))
    return out


def bridges():
    return [(c, v["ref"]) for c, v in RUNS.items() if v["ref"]]


def _files(cand, ref):
    root = f"{RES}/s2"
    return f"{root}/{cand}@bridge_perquery.parquet", f"{root}/{ref}_perquery.parquet"


def cosine_for(cand, ref):
    ac, ic, _ = feat_paths(cand)
    ar, ir, _ = feat_paths(ref)
    idc, idr = np.load(ic), np.load(ir)
    common = np.intersect1d(idc, idr)
    if len(common) != len(idc) or len(common) != len(idr):
        raise ValueError(f"mol_id sets differ: {cand} {len(idc)}, {ref} {len(idr)}, common {len(common)}")
    a, b = np.load(ac, mmap_mode="r"), np.load(ar, mmap_mode="r")
    pc, pr = np.argsort(idc), np.argsort(idr)   # align both to sorted mol_id
    return layer_cosine(a[pc], b[pr])


def delta_rows(cand, ref, fc, fr):
    pc, pr = pd.read_parquet(fc), pd.read_parquet(fr)
    rows = []
    for tgt, metric in ROWS:
        for tname, splits in TABLES.items():
            a = pc[(pc.method == "wproc") & (pc.feature_set == cand) & (pc.target == tgt)]
            b = pr[(pr.method == "wproc") & (pr.feature_set == ref) & (pr.target == tgt)]
            rows.append(dict(target=tgt, metric=metric, table=tname, **paired_delta(a, b, metric, splits)))
    return rows


def ridge_info(cand, ref, fc, fr):
    pc, pr = pd.read_parquet(fc), pd.read_parquet(fr)
    rows = []
    for metric in ("top1", "top5"):
        for tname, splits in TABLES.items():
            a = pc[(pc.method == "ridge_concat") & (pc.feature_set == f"letters_name+{cand}") & (pc.target == "pom")]
            b = pr[(pr.method == "ridge_concat") & (pr.feature_set == f"letters_name+{ref}") & (pr.target == "pom")]
            rows.append(dict(target="pom", metric=metric, table=tname, **paired_delta(a, b, metric, splits)))
    return rows


def _tbl(rows):
    h = "| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |\n|---|---|---|---|---|---|---|\n"
    return h + "".join(f"| {r['target']} | {r['metric']} | {r['table']} | {r['mean']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | "
                       f"[{r['lo_clu']:+.4f}, {r['hi_clu']:+.4f}] | {r['n_better']}/{r['n_splits']} |\n" for r in rows)


def main():
    bl = json.load(open(f"{RES}/s2_best_layers.json"))
    md = ["# Stage 2 precision equivalence", "",
          f"Rule: a bridge is EQUIVALENT only if, for pom top1, pom top5 and iso nn_jaccard (wproc k=256, candidate minus reference at the reference's best layers) "
          f"on both tables (struct s1..s4, namefam20 s0..s19), both the hierarchical and the molecule-cluster 95% CI lie inside [-{MARGIN}, +{MARGIN}].", ""]
    summary = []
    for cand, ref in bridges():
        fc, fr = _files(cand, ref)
        if not (os.path.exists(fc) and os.path.exists(fr)):
            summary.append(f"- `{cand}` vs `{ref}`: pending (missing per-query files)")
            continue
        rows = delta_rows(cand, ref, fc, fr)
        eq = equivalent(rows)
        verdict = "EQUIVALENT" if eq else "NOT EQUIVALENT"
        worst = max(max(abs(r[k]) for k in ("lo", "hi", "lo_clu", "hi_clu")) for r in rows)
        summary.append(f"- `{cand}` vs `{ref}`: {verdict} (worst CI bound {worst:.4f})")
        cos = cosine_for(cand, ref)
        best = {bl[ref]["wproc_pom"]: "pom best", bl[ref]["wproc_iso"]: "iso best"}
        if bl[ref]["wproc_pom"] == bl[ref]["wproc_iso"]:
            best = {bl[ref]["wproc_pom"]: "pom and iso best"}
        md += [f"## {cand} vs {ref}: {verdict}", "", f"Reference best layers: pom {bl[ref]['wproc_pom']}, iso {bl[ref]['wproc_iso']}. "
               f"Worst absolute CI bound {worst:.4f}.", "", "### Per-layer cosine (mean over molecules)", "", "| layer | cosine | note |\n|---|---|---|"]
        md += [f"| {l} | {c:.6f} | {best.get(l, '')} |" for l, c in enumerate(cos)]
        md += ["", f"min cosine {cos.min():.6f} at layer {int(cos.argmin())}.", "", "### Delta table (wproc, candidate minus reference)", "", _tbl(rows)]
        md += ["### Information only: ridge letters_name+candidate vs letters_name+reference (not part of the verdict)", "", _tbl(ridge_info(cand, ref, fc, fr))]
    md[4:4] = ["## Summary", ""] + summary + [""]
    text = "\n".join(md) + "\n"
    assert chr(0x2014) not in text
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    open(guard_write(OUT_MD), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
