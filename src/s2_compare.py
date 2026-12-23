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
from s1f_report import DESC, _fb

MARGIN = 0.02
TABLES = {"struct": [f"struct_s{i}" for i in range(1, 5)], "namefam20": [f"namefam20_s{i}" for i in range(20)]}
ROWS = (("pom", "top1"), ("pom", "top5"), ("iso", "nn_jaccard"))   # (target, metric); wproc only
DESC_ROWS = (("pom", "rank_pct"), ("pom", "nn_jaccard"), ("iso", "top1"), ("iso", "top5"), ("iso", "rank_pct"))   # information only, never in the verdict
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


def _check_layers(df, name, tgt, layer):
    """Every wproc row of this run and target must sit at `layer`, with k == 256 (guards a stale tag or a wrong rerun)."""
    assert len(df) > 0, (name, tgt)
    assert set(df.layer) == {layer}, (name, tgt, set(df.layer), layer)
    assert set(df.k) == {256}, (name, tgt, set(df.k))


def delta_rows(cand, ref, fc, fr, layers=None, rows_spec=ROWS):
    """Delta rows (candidate minus reference, wproc). layers = {"pom": L, "iso": L}: when given, both sides are asserted to sit at those layers."""
    pc, pr = pd.read_parquet(fc), pd.read_parquet(fr)
    rows = []
    for tgt, metric in rows_spec:
        for tname, splits in TABLES.items():
            a = pc[(pc.method == "wproc") & (pc.feature_set == cand) & (pc.target == tgt)]
            b = pr[(pr.method == "wproc") & (pr.feature_set == ref) & (pr.target == tgt)]
            if layers is not None:
                _check_layers(a, cand, tgt, layers[tgt]); _check_layers(b, ref, tgt, layers[tgt])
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


def ref_layers(bl, ref):
    return {"pom": int(bl[ref]["wproc_pom"]), "iso": int(bl[ref]["wproc_iso"])}


def own_files(cand, ref):
    root = f"{RES}/s2"
    return f"{root}/{cand}_perquery.parquet", f"{root}/{ref}_perquery.parquet"


def own_layer_rows(cand, ref, bl):
    """INFORMATION ONLY: candidate and reference each at their own struct_s0-chosen layers (the untagged per-query files). None when a file is missing."""
    fc, fr = own_files(cand, ref)
    if not (os.path.exists(fc) and os.path.exists(fr)) or cand not in bl or ref not in bl:
        return None
    return _own_rows(cand, ref, fc, fr, bl)


def _own_rows(cand, ref, fc, fr, bl):
    pc, pr = pd.read_parquet(fc), pd.read_parquet(fr)
    for df, name in ((pc, cand), (pr, ref)):
        for tgt in ("pom", "iso"):
            w = df[(df.method == "wproc") & (df.feature_set == name) & (df.target == tgt)]
            _check_layers(w, name, tgt, int(bl[name][f"wproc_{tgt}"]))
    return delta_rows(cand, ref, fc, fr)


def disclosure(bl, act, pairs=None):
    """One sentence stating that 4-bit can shift the chosen layer (actual shifts from the json), that the 7B/14B rows use 4-bit-chosen layers and the 4-bit activation dtype.
    bl: s2_best_layers.json dict; act: {run: activation dtype string}."""
    pairs = pairs or [(c, r) for c, r in bridges() if RUNS[c]["dtype"] == "4bit"]
    sh = []
    for cand, ref in pairs:
        if cand in bl and ref in bl:
            sh.append(f"{cand} chose pom {bl[cand]['wproc_pom']} and iso {bl[cand]['wproc_iso']} against {ref} pom {bl[ref]['wproc_pom']} and iso {bl[ref]['wproc_iso']}")
    dt = sorted({v.split(".")[-1] for k, v in act.items() if k in dict(pairs) and v})
    dts = " and ".join(dt) if dt else "unrecorded"
    return ("Note on layer choice and precision: 4-bit quantization can shift the layer a model chooses on struct_s0 (" + "; ".join(sh) + "), "
            "so the 7B and 14B ladder rows use layers chosen by the 4-bit model itself, which the fixed-layer bridges above do not test; "
            f"the 4-bit MLX activations are {dts} (meta activation_dtype), not the float32 or bfloat16 of the HF runs.")


def reliable_sentence(rows):
    """One sentence listing every row whose two-CI verdict is not "no reliable difference" (target, metric, table, mean), generated from the rows."""
    who = {"A better": "candidate better", "B better": "reference better"}
    hit = [r for r in rows if r["verdict"] != "no reliable difference"]
    if not hit:
        return "No descriptive row shows a reliable difference."
    return ("Descriptive rows whose two-CI verdict is not \"no reliable difference\": "
            + "; ".join(f"{r['target']} {r['metric']} {r['table']} (mean {r['mean']:+.4f}, {who.get(r['verdict'], r['verdict'])})" for r in hit) + ".")


DESC_NOTE = (f"No equivalence margin is applied to these rows (the +/-{MARGIN} margin was set for pom top1, pom top5 and iso nn_jaccard only); "
             "they do not change the verdict. Mean is raw candidate minus reference; rank_pct: lower is better, so a negative mean favours the candidate. "
             "n_better counts splits where the candidate is better (lower for rank_pct).")


def _tbl(rows):
    h = "| target | metric | table | mean | hier CI | cluster CI | n_better/n_splits |\n|---|---|---|---|---|---|---|\n"
    return h + "".join(f"| {r['target']} | {r['metric']} | {r['table']} | {r['mean']:+.4f} | [{_fb(r['lo'])}, {_fb(r['hi'])}] | "
                       f"[{_fb(r['lo_clu'])}, {_fb(r['hi_clu'])}] | {r['n_better']}/{r['n_splits']} |\n" for r in rows)


def bridge_section(cand, ref, bl, fc, fr, own, cos):
    """(verdict, worst CI bound, markdown lines) of one bridge. fc, fr: bridge per-query files; own: (candidate, reference) untagged files or None;
    cos: per-layer cosines or None (skipped). The verdict uses only the 6 ROWS; the DESC_ROWS table and the own-layer table are information only."""
    layers = ref_layers(bl, ref)
    rows = delta_rows(cand, ref, fc, fr, layers=layers)
    eq = equivalent(rows)
    verdict = "EQUIVALENT" if eq else "NOT EQUIVALENT"
    worst = max(max(abs(r[k]) for k in ("lo", "hi", "lo_clu", "hi_clu")) for r in rows)
    md = [f"## {cand} vs {ref}: {verdict}", "", f"Reference best layers: pom {bl[ref]['wproc_pom']}, iso {bl[ref]['wproc_iso']}. Worst absolute CI bound {worst:.4f}.", ""]
    if cos is not None:
        best = {bl[ref]["wproc_pom"]: "pom best", bl[ref]["wproc_iso"]: "iso best"}
        if bl[ref]["wproc_pom"] == bl[ref]["wproc_iso"]:
            best = {bl[ref]["wproc_pom"]: "pom and iso best"}
        md += ["### Per-layer cosine (mean over molecules)", "", "| layer | cosine | note |\n|---|---|---|"]
        md += [f"| {l} | {c:.6f} | {best.get(l, '')} |" for l, c in enumerate(cos)]
        md += ["", f"min cosine {cos.min():.6f} at layer {int(cos.argmin())}.", ""]
    md += ["### Delta table (wproc, candidate minus reference)", "", _tbl(rows)]
    desc_rows = delta_rows(cand, ref, fc, fr, layers=layers, rows_spec=DESC_ROWS)
    md += ["### Information only: remaining metrics at the reference's layers (not part of the verdict)", "", DESC, "",
           "Same layers and columns as the delta table above, for the metrics the verdict does not use. " + DESC_NOTE, "",
           _tbl(desc_rows), reliable_sentence(desc_rows), ""]
    md += ["### Information only: ridge letters_name+candidate vs letters_name+reference (not part of the verdict)", "", _tbl(ridge_info(cand, ref, fc, fr))]
    own_rows = None
    if own is not None and os.path.exists(own[0]) and os.path.exists(own[1]) and cand in bl and ref in bl:
        own_rows = _own_rows(cand, ref, own[0], own[1], bl)
    pend = "pending (missing per-query files)\n"
    md += ["### Information only: each side at its own chosen layers (not part of the pre-registered verdict)", "",
           (f"Candidate `{cand}` chose pom {bl[cand]['wproc_pom']}, iso {bl[cand]['wproc_iso']}; reference `{ref}` chose pom {bl[ref]['wproc_pom']}, iso {bl[ref]['wproc_iso']}. "
            if own_rows is not None else "")
           + "Same delta rows (wproc k=256, candidate minus reference) but each side at the layers it selects for itself on struct_s0, as the ladder rows are evaluated. "
           "The EQUIVALENT / NOT EQUIVALENT verdict above is unchanged by this table.", "",
           pend if own_rows is None else _tbl(own_rows)]
    return verdict, worst, md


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
        verdict, worst, sec = bridge_section(cand, ref, bl, fc, fr, own_files(cand, ref), cosine_for(cand, ref))
        summary.append(f"- `{cand}` vs `{ref}`: {verdict} (worst CI bound {worst:.4f})")
        md += sec
    act = {}
    for cand, _ in bridges():
        try:
            act[cand] = json.load(open(feat_paths(cand)[2]))["activation_dtype"]
        except (OSError, KeyError):
            pass
    md += ["## Layer choice and activation dtype", "", disclosure(bl, act), ""]
    md[4:4] = ["## Summary", ""] + summary + [""]
    text = "\n".join(md) + "\n"
    assert chr(0x2014) not in text
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    open(guard_write(OUT_MD), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
