"""Stage 2 conclusions report: writes results/v2/s2_conclusions.md from the stage 2 per-query files.
build(frames, best, bridges, ladder, runs, tables, exclude_ids) -> markdown string (no file I/O); main() loads the files and writes the report.
frames: {run: per-query frame, "_bases": bases frame}; a ladder model without a frame is shown as pending (re-run later, no code change).
bridges: {candidate: (verdict, rows)} from bridge_status(); verdicts are recomputed through s2_compare, never parsed from markdown.
Run: .venv-llm/bin/python -I src/s2_report.py"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from s1f_stats import paired_delta, perq_values, METRICS
from s1f_report import struct_s0_test, _drop_mols, _fmt, _ms, _ci, _symbol, agreement_grid, LEGEND, DESC

LADDER = ["q0p5b_mean", "base_A_mean", "q3b_bf16_mean", "q7b_4bit_mean", "q14b_4bit_mean"]
TABLES = {"struct_v2": [f"struct_s{i}" for i in range(1, 5)], "namefam20": [f"namefam20_s{i}" for i in range(20)]}
TABLE_LABEL = {"struct_v2": "struct v2 (s1..s4)", "namefam20": "namefam20 (s0..s19)"}
HREF = "base_A_mean"
METRICS2 = ("top1", "top5")
DTYPE_LABEL = {"fp32": "fp32", "bf16": "bf16", "4bit": "4-bit"}
# (id, subsets) per trained model M; A and B are defined in _pair
PRIMARY = [("a", ("common",)), ("d", ("all",)), ("f", ("all",)), ("h", ("all", "common"))]
EXPLORATORY = [("g", ("all",)), ("a", ("all", "systematic"))]
# descriptive contrasts of sections 2b and 2c: every contrast on all four metrics and both targets
DESCRIPTIVE = [("a", ("all", "common", "systematic")), ("d", ("all",)), ("f", ("all",)), ("g", ("all",)), ("h", ("all", "common"))]
TARGETS = ("pom", "iso")
SUB = {"all": None, "common": "common", "systematic": "systematic"}
NOTE = ("Verdicts require two 95% percentile bootstrap intervals to exclude zero: a split-then-query bootstrap and a molecule-cluster bootstrap "
        "that resamples molecules shared across overlapping splits with fitted models held fixed. Intervals are per contrast, not adjusted for the "
        "number of contrasts, and conditional on this molecule set. On overlapping split sets (namefam20) cite only the verdict column. "
        "Ranks are conditional on each split's candidate set of test molecules.\n")


def exploratory(run, bridges, runs):
    """True when the precision bridge that licenses this run is NOT EQUIVALENT or pending."""
    ok = lambda c: bridges.get(c, ("pending", None))[0] == "EQUIVALENT"
    if run == "q3b_bf16_mean" and not ok("q1p5b_bf16_mean"):
        return True
    return runs[run]["dtype"] == "4bit" and not (ok("q1p5b_4bit_mean") and ok("q3b_4bit_mean"))


def bridge_status(root=None, best=None):
    """{candidate: (verdict, rows)} for every bridge, recomputed through s2_compare. verdict: EQUIVALENT, NOT EQUIVALENT or pending."""
    import s2_compare
    out = {}
    for cand, ref in s2_compare.bridges():
        fc, fr = s2_compare._files(cand, ref)
        if root:
            fc, fr = fc.replace(s2_compare.RES, root), fr.replace(s2_compare.RES, root)
        if not (os.path.exists(fc) and os.path.exists(fr)):
            out[cand] = ("pending", None)
            continue
        rows = s2_compare.delta_rows(cand, ref, fc, fr, layers=s2_compare.ref_layers(best, ref) if best else None)
        out[cand] = ("EQUIVALENT" if s2_compare.equivalent(rows) else "NOT EQUIVALENT", rows)
    return out


def bridge_descriptive(best):
    """{candidate: rows of the DESC_ROWS metrics at the reference's layers, or None when a per-query file is missing}. Information only."""
    import s2_compare
    out = {}
    for cand, ref in s2_compare.bridges():
        fc, fr = s2_compare._files(cand, ref)
        ok = os.path.exists(fc) and os.path.exists(fr)
        out[cand] = s2_compare.delta_rows(cand, ref, fc, fr, layers=s2_compare.ref_layers(best, ref), rows_spec=s2_compare.DESC_ROWS) if ok else None
    return out


def _get(frames, run, fs, method, tg, k=None):
    """Per-query frame of one config from run's file, or None. k is not filtered unless given (one k per config in the stage 2 files)."""
    df = frames.get(run)
    if df is None:
        return None
    m = (df["feature_set"] == fs) & (df["method"] == method) & (df["target"] == tg)
    if k is not None:
        m &= df["k"] == k
    g = df[m]
    return g if len(g) else None


def _wproc(frames, run, fs, tg):
    return _get(frames, run, fs, "wproc", tg, 256)


def _pair(frames, cid, M, runs, tg="pom"):
    """(A frame, B frame, label) of contrast cid for trained model M on target tg, or (None, None, label) when a side is missing; label None when not defined for M."""
    rand = runs[M]["rand"]
    if cid == "a":
        return _wproc(frames, M, M, tg), _wproc(frames, "_bases", "letters_name", tg), f"a. {M} vs letters_name"
    if cid == "d":
        return (_get(frames, M, f"letters_name+{M}", "ridge_concat", tg), _get(frames, "_bases", "letters_name@named", "ridge_concat", tg),
                f"d. letters_name+{M} vs letters_name@named")
    if cid == "f":
        if not rand:
            return None, None, None
        return (_get(frames, M, f"letters_name+{M}", "ridge_concat", tg), _get(frames, rand, f"letters_name+{rand}", "ridge_concat", tg),
                f"f. letters_name+{M} vs letters_name+{rand}")
    if cid == "g":
        return (_get(frames, M, f"chem_fp+{M}", "ridge_concat", tg), _get(frames, "_bases", "chem_fp@named", "ridge_concat", tg),
                f"g. chem_fp+{M} vs chem_fp@named")
    if cid == "h":
        if M == HREF:
            return None, None, None
        return _wproc(frames, M, M, tg), _wproc(frames, HREF, HREF, tg), f"h. {M} vs {HREF}"
    raise ValueError(cid)


def _delta(pa, pb, metric, splits, subset, excl=None):
    if pa is None or pb is None:
        return None
    if excl:
        pa, pb = _drop_mols(pa, excl), _drop_mols(pb, excl)
    try:
        return paired_delta(pa, pb, metric, splits, subset)
    except ValueError as e:
        if "zero queries" in str(e):
            return None
        raise


def _label(M, runs, bridges):
    return f"{M} (exploratory)" if exploratory(M, bridges, runs) else M


def _present(M, frames):
    return M in frames


def _contrast_lines(models, frames, runs, bridges, tables, specs, excl, robust):
    L = []
    head = "| model | table | contrast | subset | metric | mean | hier CI | cluster CI | verdict |" + (" robustness verdict |" if robust else "")
    L += [head, "|---|---|---|---|---|---|---|---|---|" + ("---|" if robust else "")]
    skipped = []
    for M in models:
        lab = _label(M, runs, bridges)
        if not _present(M, frames):
            L.append(f"| {lab} | pending (no per-query file) |" + " |" * (6 + robust) + " |")
            continue
        for tname, splits in tables.items():
            for cid, subs in specs:
                pa, pb, name = _pair(frames, cid, M, runs)
                if name is None:
                    if cid == "f":
                        skipped.append(M)
                    continue
                for sn in subs:
                    for m in METRICS2:
                        r = _delta(pa, pb, m, splits, SUB[sn])
                        rb = _delta(pa, pb, m, splits, SUB[sn], excl=excl) if (robust and excl) else None
                        if r is None:
                            cell = "pending" if (pa is None or pb is None) else "n/a"    # a missing partner frame is pending, no queries is n/a
                            L.append(f"| {lab} | {TABLE_LABEL[tname]} | {name} | {sn} | {m} | " + " | ".join([cell] * 4) + " |" + (f" {cell} |" if robust else ""))
                        else:
                            rob = "" if not robust else (" n/a |" if rb is None else f" {rb['verdict']} |")
                            L.append(f"| {lab} | {TABLE_LABEL[tname]} | {name} | {sn} | {m} | {_fmt(r['mean'])} | {_ci(r['lo'], r['hi'])} | "
                                     f"{_ci(r['lo_clu'], r['hi_clu'])} | {r['verdict']} |" + rob)
    for M in dict.fromkeys(skipped):
        L.append(f"\nf skipped for {M}: no random control in the registry.")
    return L


def _section0(models, frames, runs, bridges, tables, excl):
    L = ["## 0. Primary family\n",
         "Fixed before results. For each trained ladder model M, target pom, metrics top1 and top5, tables struct v2 (s1..s4) and namefam20: "
         "(a) M vs letters_name, common subset; (d) letters_name+M vs letters_name@named, all; (f) letters_name+M vs letters_name+rand(M), all, "
         "only where a random control exists; (h) M vs base_A_mean (1.5B fp32), all and common, for M other than base_A_mean. "
         "Every other contrast in this file is exploratory. The rule is the stage 1f rule (both CIs exclude 0 on the same side).\n",
         "The robustness verdict applies the same rule with the struct_s0 test molecules removed from every split (both sides); it is n/a when "
         "no struct split file is supplied. Ranks are not recomputed after the removal.\n",
         "A model is marked exploratory when its precision bridge is NOT EQUIVALENT or pending: q3b_bf16_mean if bridge 1 fails, every 4-bit model "
         "(7B, 14B) if bridge 2 or 3 fails (see section 3).\n"]
    return L + _contrast_lines(models, frames, runs, bridges, tables, PRIMARY, excl, True) + [
        "", "Section 2b and the agreement grid in section 2c show every contrast on all four metrics and both targets.\n"]


def _mean_sd(frames, run, fs, tg, metric, splits, sub, method="wproc"):
    """mean +- sd over splits of a config's metric; wproc rows are filtered to k=256, ridge_concat rows are not filtered by k."""
    g = _wproc(frames, run, fs, tg) if method == "wproc" else _get(frames, run, fs, method, tg)
    if g is None:
        return None
    vals = []
    for s in splits:
        f = g[g["split"] == s]
        if len(f) == 0:
            continue
        mask = np.ones(len(f), bool) if sub is None else (f["name_type"] == sub).to_numpy()
        if mask.any():
            vals.append(perq_values(f, metric)[mask].mean())
    return _ms(vals) if vals else None


def _cells(frames, run, fs, tg, splits, sub, method="wproc"):
    """The four metric cells of one config, n/a where a metric has no data, pending when the frame is absent."""
    g = _wproc(frames, run, fs, tg) if method == "wproc" else _get(frames, run, fs, method, tg)
    if g is None:
        return ["pending"] * len(METRICS)
    return [_mean_sd(frames, run, fs, tg, m, splits, sub, method) or "n/a" for m in METRICS]


def _rand_controls(models, runs, frames):
    """Random-control runs registered as some ladder model's rand and having a per-query frame, in ladder order, deduplicated."""
    return list(dict.fromkeys(runs[M]["rand"] for M in models if runs[M]["rand"] and runs[M]["rand"] in frames))


def _run_info(run, runs):
    from common_s2 import RUNS
    return runs.get(run) or RUNS[run]


def _section1(models, frames, best, runs, bridges, tables):
    L = ["## 1. Scaling table\n",
         "Mean \u00b1 sd over the table's splits, wproc k=256, each model at its own struct_s0-chosen layers for the target shown "
         "(layer, relative depth = layer / num_hidden_layers). Four metrics, one table per target. rank_pct: lower is better. "
         "Reference rows: letters_name (spelling) and chem_fp (structure). Random-control rows are the untrained twins of the ladder models. "
         "Rows with no per-query file yet are pending.\n"]
    rows = [(M, _label(M, runs, bridges), M) for M in models] + [(R, f"{R} (random weights)", R) for R in _rand_controls(models, runs, frames)]
    for tname, splits in tables.items():
        for sn in ("all", "common"):
            for tg in TARGETS:
                L += [f"### {TABLE_LABEL[tname]}, {sn} test names, target {tg}\n",
                      "| model | size | precision | layer (rel) | top1 | top5 | rank_pct | nn_jaccard |", "|---|---|---|---|---|---|---|---|"]
                for M, lab, run in rows:
                    r = _run_info(run, runs)
                    head = f"| {lab} | {r['size']} | {DTYPE_LABEL[r['dtype']]} |"
                    if not _present(run, frames) or run not in best:
                        L.append(head + " pending | " + " | ".join(["pending"] * len(METRICS)) + " |")
                        continue
                    b = best[run]
                    lay = f"{b[f'wproc_{tg}']} ({b[f'wproc_{tg}'] / b['n_layers']:.2f})"
                    L.append(head + f" {lay} | " + " | ".join(_cells(frames, run, run, tg, splits, SUB[sn])) + " |")
                for fs in ("letters_name", "chem_fp"):
                    L.append(f"| {fs} | reference | n/a | n/a | " + " | ".join(_cells(frames, "_bases", fs, tg, splits, SUB[sn])) + " |")
                L.append("")
    return L


def _section1b(models, frames, runs, bridges, tables):
    L = ["### Combinations (ridge_concat)\n", DESC + "\n",
         "Ridge on concatenated train-fit PCA blocks; compare only within this table (the ridge pipeline scores letters_name lower than wproc does). "
         "Subset all; mean \u00b1 sd over the table's splits. rank_pct: lower is better.\n"]
    sets = [("letters_name@named", "_bases", "letters_name@named")]
    for M in models:
        sets.append((f"letters_name+{M}", M, f"letters_name+{M}"))
        if runs[M]["rand"]:
            sets.append((f"letters_name+rand({M})", runs[M]["rand"], f"letters_name+{runs[M]['rand']}"))
    sets.append(("chem_fp@named", "_bases", "chem_fp@named"))
    sets += [(f"chem_fp+{M}", M, f"chem_fp+{M}") for M in models]
    for tname, splits in tables.items():
        for tg in TARGETS:
            L += [f"#### {TABLE_LABEL[tname]}, target {tg}\n", "| feature set | top1 | top5 | rank_pct | nn_jaccard |", "|---|---|---|---|---|"]
            for name, run, fs in sets:
                L.append(f"| {name} | " + " | ".join(_cells(frames, run, fs, tg, splits, None, "ridge_concat")) + " |")
            L.append("")
    return L


def _section2(models, frames, runs, bridges, tables):
    L = ["## 2. Exploratory contrasts\n",
         "Not part of the primary family. g: chem_fp+M vs chem_fp@named (all). a on all and systematic test names (the primary a is on common). "
         "Target pom; same rule, same tables.\n"]
    return L + _contrast_lines(models, frames, runs, bridges, tables, EXPLORATORY, None, False) + [""]


def _descriptive_results(models, frames, runs, tables):
    """{(M, table, cid, subset, tg, metric): paired_delta result or None}, computed once for sections 2b and 2c."""
    res = {}
    for M in models:
        if not _present(M, frames):
            continue
        for tname, splits in tables.items():
            for cid, subs in DESCRIPTIVE:
                for tg in TARGETS:
                    pa, pb, name = _pair(frames, cid, M, runs, tg)
                    if name is None:
                        continue
                    for sn in subs:
                        for m in METRICS:
                            res[(M, tname, cid, sn, tg, m)] = _delta(pa, pb, m, splits, SUB[sn])
    return res


def _section2b(models, frames, runs, bridges, tables, res):
    L = ["## 2b. All-metric contrasts (descriptive)\n", DESC + "\n",
         "Every ladder contrast on all four metrics and both targets, same rule and tables as section 2. "
         "Mean is raw A minus B; for rank_pct a negative mean favours A. rank_pct: lower is better.\n",
         "The pom top1 and top5 cells of the primary contrasts repeat section 0, which is authoritative and also carries the robustness verdict.\n",
         "| model | table | contrast | subset | target | metric | mean | hier CI | cluster CI | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    skipped = []
    for M in models:
        lab = _label(M, runs, bridges)
        if not _present(M, frames):
            L.append(f"| {lab} | pending (no per-query file) |" + " |" * 8)
            continue
        for tname in tables:
            for cid, subs in DESCRIPTIVE:
                name = _pair(frames, cid, M, runs)[2]
                if name is None:
                    if cid == "f":
                        skipped.append(M)
                    continue
                for sn in subs:
                    for tg in TARGETS:
                        pa, pb, _ = _pair(frames, cid, M, runs, tg)
                        for m in METRICS:
                            r = res[(M, tname, cid, sn, tg, m)]
                            pre = f"| {lab} | {TABLE_LABEL[tname]} | {name} | {sn} | {tg} | {m} | "
                            if r is None:
                                cell = "pending" if (pa is None or pb is None) else "n/a"    # section 0 rule
                                L.append(pre + " | ".join([cell] * 4) + " |")
                            else:
                                L.append(pre + f"{_fmt(r['mean'])} | {_ci(r['lo'], r['hi'])} | {_ci(r['lo_clu'], r['hi_clu'])} | {r['verdict']} |")
    for M in dict.fromkeys(skipped):
        L.append(f"\nf skipped for {M}: no random control in the registry.")
    return L + [""]


def _section2c(models, frames, runs, bridges, tables, res):
    L = ["## 2c. Agreement grid (descriptive)\n", DESC + "\n", LEGEND + "\n",
         "The pom top1 and top5 cells of the primary contrasts repeat section 0, which is authoritative and also carries the robustness verdict.\n"]
    keys, lab, skipped = [], {}, []
    for M in models:
        if not _present(M, frames):
            keys.append((M, None, None))
            lab[(M, None, None)] = f"{_label(M, runs, bridges)}: pending (no per-query file)"
            continue
        for cid, subs in DESCRIPTIVE:
            name = _pair(frames, cid, M, runs)[2]
            if name is None:
                if cid == "f":
                    skipped.append(M)
                continue
            for sn in subs:
                keys.append((M, cid, sn))
                lab[(M, cid, sn)] = f"{_label(M, runs, bridges)}: {name} ({sn})"
    for tname in tables:
        rows = {(k, tg, m): res.get((k[0], tname, k[1], k[2], tg, m)) for k in keys for tg in TARGETS for m in METRICS}
        L += [f"### {TABLE_LABEL[tname]}\n"] + agreement_grid(rows, keys, lambda k: lab[k]) + [""]
    for M in dict.fromkeys(skipped):
        L.append(f"f skipped for {M}: no random control in the registry.\n")
    return L


def _section3(bridges, best=None, act=None, desc=None):
    import s2_compare
    L = ["## 3. Precision bridges\n",
         "Recomputed from the per-query files through s2_compare (not parsed from s2_precision.md). A bridge is EQUIVALENT only if, for pom top1, "
         "pom top5 and iso nn_jaccard on both tables (struct s1..s4, namefam20 s0..s19), both the hierarchical and the molecule-cluster 95% CI of "
         f"(candidate minus reference) lie inside [-{s2_compare.MARGIN}, +{s2_compare.MARGIN}]. Bridge 1 failing makes q3b_bf16_mean exploratory; "
         "bridge 2 or 3 failing makes every 4-bit model exploratory.\n"]
    for i, (cand, ref) in enumerate(s2_compare.bridges(), 1):
        v, rows = bridges.get(cand, ("pending", None))
        L.append(f"### Bridge {i}: {cand} vs {ref}: {v}\n")
        if rows is None:
            L.append("Pending: the candidate or reference per-query file is missing.\n")
        else:
            worst = max(max(abs(r[k]) for k in ("lo", "hi", "lo_clu", "hi_clu")) for r in rows)
            L += [f"Worst absolute CI bound {worst:.4f}.\n", s2_compare._tbl(rows)]
            if desc and desc.get(cand):
                L += [f"#### Bridge {i}, remaining metrics at the reference's layers (descriptive, not part of the verdict)\n", DESC + "\n",
                      "Same layers and columns as the table above. " + s2_compare.DESC_NOTE + "\n", s2_compare._tbl(desc[cand]),
                      s2_compare.reliable_sentence(desc[cand]) + "\n"]
    if best is not None:
        L += [s2_compare.disclosure(best, act or {}) + " Each side at its own chosen layers is tabulated for information in s2_precision.md; it is not part of the verdict.\n"]
    return L


def build(frames, best, bridges, ladder=None, runs=None, tables=None, exclude_ids=None, act=None, desc=None):
    from common_s2 import RUNS
    ladder, runs, tables = ladder or LADDER, runs or RUNS, tables or TABLES
    L = ["# Stage 2 conclusions\n", NOTE,
         "Stage 2 scaling ladder: Qwen2.5 base models, mean-pooled name-span hidden states, frozen stage 1 retrieval protocol. "
         "Models without a per-query file are listed as pending; re-run `src/s2_report.py` once their files exist.\n"]
    res = _descriptive_results(ladder, frames, runs, tables)
    out = L + _section0(ladder, frames, runs, bridges, tables, exclude_ids) + _section1(ladder, frames, best, runs, bridges, tables) \
        + _section1b(ladder, frames, runs, bridges, tables) + _section2(ladder, frames, runs, bridges, tables) \
        + _section2b(ladder, frames, runs, bridges, tables, res) + _section2c(ladder, frames, runs, bridges, tables, res) + _section3(bridges, best, act, desc)
    return "\n".join(out)


def main():
    from common_s1 import ROOT, RES, guard_write, pread
    from common_s2 import feat_paths
    from common_s2 import RUNS
    root = f"{RES}/s2"
    frames = {}
    for run in list(RUNS) + ["_bases"]:
        p = f"{root}/{run}_perquery.parquet"
        if os.path.exists(p):
            frames[run] = pd.read_parquet(p)
    best = json.load(open(f"{RES}/s2_best_layers.json"))
    sp = pd.read_parquet(pread("splits.parquet"))
    excl = struct_s0_test({"struct": sp})
    act = {}
    for run in RUNS:
        try:
            act[run] = json.load(open(feat_paths(run)[2]))["activation_dtype"]
        except (OSError, KeyError):
            pass
    text = build(frames, best, bridge_status(best=best), exclude_ids=excl, act=act, desc=bridge_descriptive(best))
    assert chr(0x2014) not in text
    out = guard_write(f"{RES}/s2_conclusions.md")
    open(out, "w").write(text)
    print("wrote", out)


if __name__ == "__main__":
    main()
