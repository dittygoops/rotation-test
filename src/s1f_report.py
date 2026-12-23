"""Stage 1f conclusions report: writes results/v2/s1f_conclusions.md from the per-query tables.
build(tables, best, splits=None) -> markdown string (no file I/O); main() loads the tables and writes the file.
tables: dict keyed by split set (any subset of TABLE_KEYS may be present; absent ones give n/a cells).
best: dict with the same keys as tables; each value is that table's best-layer dict (v1 tables were computed at the v1 best layers)."""
import os, sys, re, json, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from s1f_stats import perq_values, paired_delta, METRICS

# key -> (label, drop the _s0 split?)
TABLE_KEYS = {
    "struct_v1": ("struct v1", True),
    "struct_v2": ("struct v2", True),
    "namefam_v1": ("namefam v1 (v1 code, v1 splits)", True),
    "namefam_v2_v1splits": ("namefam v2 code, v1 splits", True),
    "namefam_v2": ("namefam v2 code, v2 splits", True),
    "namefam20": ("namefam20 (all 20)", False),
}
SUBSETS = {"all": None, "common": "common", "systematic": "systematic"}
HEAD_FS = ["rand_A_mean", "base_A_mean", "inst_A_mean", "letters_name", "letters_iupac", "minilm_name", "base_IUPAC", "chem_fp",
           "base_ID", "letters_name@named", "letters_name+base_A_mean", "letters_name+rand_A_mean", "chem_fp@named", "chem_fp+base_A_mean"]
# (id, A, B, subsets); ridge_concat is used when the name has '@' or '+'
CONTRASTS = [
    ("a", "base_A_mean", "letters_name", ("all", "common", "systematic")),
    ("b", "inst_A_mean", "letters_name", ("all", "common")),
    ("c", "base_A_mean", "rand_A_mean", ("all",)),
    ("d", "letters_name+base_A_mean", "letters_name@named", ("all",)),
    ("e", "letters_name+rand_A_mean", "letters_name@named", ("all",)),
    ("f", "letters_name+base_A_mean", "letters_name+rand_A_mean", ("all",)),
    ("g", "chem_fp+base_A_mean", "chem_fp@named", ("all",)),
]
SHORT = {"A better": "A better", "B better": "B better", "no reliable difference": "no reliable difference"}


def _nat(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


class _Table:
    """One per-query table with fast access to a (feature set, target) config at the frozen protocol."""
    def __init__(self, key, df, best):
        self.key, self.best = key, best
        self.groups = {k: g for k, g in df.groupby(["feature_set", "method", "k", "target"], sort=False)}
        drop = TABLE_KEYS[key][1]
        sp = sorted(df["split"].unique(), key=_nat)
        self.splits = [s for s in sp if not (drop and s.endswith("_s0"))]

    def get(self, fs, tg):
        """Per-query frame of the config, or None when the feature set is absent from this table."""
        ridge = "@" in fs or "+" in fs
        method, k = ("ridge_concat", 256 if "@" in fs else 512) if ridge else ("wproc", 256)
        g = self.groups.get((fs, method, k, tg))
        if g is None:
            return None
        if not ridge and fs in self.best:        # LLM feature set: the frozen best layer of this table
            g = g[g["layer"] == self.best[fs][f"wproc_{tg}"]]
            if len(g) == 0:
                return None
        else:                                    # layer-free feature set (stored as -1 or NaN): exactly one config
            assert g["layer"].nunique(dropna=False) == 1, f"{fs}: several layers without a best-layer entry"
        return g


def _fmt(x, nd=4):
    return f"{x:+.{nd}f}"


def _fb(x):
    """CI bound: 4 decimals, but 5 when 0 < |x| < 5e-5 so a nonzero bound that would print as +/-0.0000 still shows its sign and size (an exact 0 stays +0.0000)."""
    return _fmt(x, 5 if 0 < abs(x) < 5e-5 else 4)


def _ms(vals):
    v = np.asarray(vals, dtype=float)
    return f"{v.mean():.3f} ± {(v.std(ddof=1) if len(v) > 1 else 0.0):.3f}"


def _headline(tab, fs, tg, subset):
    g = tab.get(fs, tg)
    if g is None:
        return None
    out = {m: [] for m in METRICS}
    for s in tab.splits:
        f = g[g["split"] == s]
        if len(f) == 0:
            continue
        mask = np.ones(len(f), bool) if subset is None else (f["name_type"] == subset).to_numpy()
        if not mask.any():
            continue
        for m in METRICS:
            out[m].append(perq_values(f, m)[mask].mean())
    return out if out["top1"] else None


def _drop_mols(df, excl):
    """Rows of df whose mol_id is not in excl (ranks are kept as computed: conditional on each split's candidate set)."""
    return df[~df["mol_id"].isin(excl)]


def _contrast(tab, A, B, tg, metric, subset, excl=None):
    pa, pb = tab.get(A, tg), tab.get(B, tg)
    if pa is None or pb is None:
        return None
    if excl:
        pa, pb = _drop_mols(pa, excl), _drop_mols(pb, excl)
    return paired_delta(pa, pb, metric, tab.splits, subset)


def _section1(tabs):
    L = ["## 1. Headline per split set\n",
         "Mean ± sd over the split set's test splits (struct and namefam sets exclude _s0). LLM rows use that table's frozen best layer. "
         "rank_pct: lower is better.\n"]
    for key, tab in tabs.items():
        L.append(f"### {TABLE_KEYS[key][0]} ({len(tab.splits)} splits)\n")
        for tg in ("pom", "iso"):
            for sn, sub in SUBSETS.items():
                L.append(f"**{tg}, {sn} test names**\n")
                L.append("| feature set | top1 | top5 | rank_pct | nn_jaccard |\n|---|---|---|---|---|")
                for fs in HEAD_FS:
                    h = _headline(tab, fs, tg, sub)
                    L.append(f"| {fs} | " + " | ".join(_ms(h[m]) if h else "n/a" for m in METRICS) + " |")
                L.append("")
    return L


def _compute_contrasts(tabs):
    res = {}
    for key, tab in tabs.items():
        for cid, A, B, subs in CONTRASTS:
            for tg in ("pom", "iso"):
                for sn in subs:
                    for m in METRICS:
                        res[(key, cid, tg, sn, m)] = _contrast(tab, A, B, tg, m, SUBSETS[sn])
    return res


def _section2(tabs, res):
    L = ["## 2. Contrasts (A minus B)\n",
         "Mean is the raw A minus B over the splits (for rank_pct negative favours A). hier CI is the split-then-query bootstrap, mol CI is the CI of the "
         "across-split mean with splits fixed and queries resampled within each split, cluster CI is the molecule-cluster bootstrap. "
         "Verdict: A better or B better only if the hier CI and the cluster CI both exclude 0 on the same side; otherwise no reliable difference.\n",
         "Verdicts require two 95% percentile bootstrap intervals to exclude zero: a split-then-query bootstrap and a molecule-cluster bootstrap that resamples molecules shared across overlapping splits with fitted models held fixed. Intervals are per contrast, not adjusted for the number of contrasts, and conditional on this molecule set.\n",
         "On overlapping split sets (namefam20) the hier CI and mol CI columns are not valid on their own; cite only the verdict column. Ranks are conditional on each split's candidate set of test molecules.\n"]
    for key, tab in tabs.items():
        L.append(f"### {TABLE_KEYS[key][0]}\n")
        L.append("| contrast | target | subset | metric | mean | hier CI | mol CI | cluster CI | n_better/n_splits | verdict |\n|---|---|---|---|---|---|---|---|---|---|")
        for cid, A, B, subs in CONTRASTS:
            for tg in ("pom", "iso"):
                for sn in subs:
                    for m in METRICS:
                        r = res[(key, cid, tg, sn, m)]
                        lab = f"{cid}. {A} vs {B}"
                        if r is None:
                            L.append(f"| {lab} | {tg} | {sn} | {m} | n/a | n/a | n/a | n/a | n/a | n/a |")
                        else:
                            L.append(f"| {lab} | {tg} | {sn} | {m} | {_fmt(r['mean'])} | [{_fb(r['lo'])}, {_fb(r['hi'])}] | "
                                     f"[{_fb(r['lo_mol'])}, {_fb(r['hi_mol'])}] | [{_fb(r['lo_clu'])}, {_fb(r['hi_clu'])}] | {r['n_better']}/{r['n_splits']} | {r['verdict']} |")
        L.append("")
    return L


def _cell(r):
    return "n/a" if r is None else f"{_fmt(r['mean'])} {r['verdict']}"


def _changed(r1, r2):
    if r1 is None or r2 is None:
        return "n/a"
    return "CHANGED" if r1["verdict"] != r2["verdict"] else "same"


def _section3(tabs, res):
    cols = list(TABLE_KEYS)
    L = ["## 3. v1 vs v2 under the two-CI rule\n",
         "Side by side, not a cross-table delta: per-query pairing across code versions is not meaningful because the name types differ. "
         "Each cell is the mean A minus B and the verdict. CHANGED marks a differing verdict for struct (v1 vs v2) and for namefam "
         "(v1 vs v2 code on v2 splits). CHANGED compares verdict categories and is not a test of a difference between versions; the fix and redraw columns are differences of means with no CI.\n",
         "Attribution on namefam: fix effect = namefam v1 vs v2 code on v1 splits (same molecules, new code); redraw effect = v2 code on v1 "
         "splits vs v2 code on v2 splits (same code, new split draw). The last two columns are those differences of the means.\n"]
    L.append("| contrast | target | subset | metric | " + " | ".join(TABLE_KEYS[c][0] for c in cols) +
             " | struct | namefam | fix effect | redraw effect |\n|" + "---|" * (len(cols) + 8))
    for cid, A, B, subs in CONTRASTS:
        for tg in ("pom", "iso"):
            for sn in subs:
                for m in METRICS:
                    g = lambda k: res.get((k, cid, tg, sn, m))
                    def diff(x, y):
                        return "n/a" if x is None or y is None else _fmt(y["mean"] - x["mean"])
                    L.append(f"| {cid}. {A} vs {B} | {tg} | {sn} | {m} | " + " | ".join(_cell(g(c)) for c in cols) +
                             f" | {_changed(g('struct_v1'), g('struct_v2'))} | {_changed(g('namefam_v1'), g('namefam_v2'))} | "
                             f"{diff(g('namefam_v1'), g('namefam_v2_v1splits'))} | {diff(g('namefam_v2_v1splits'), g('namefam_v2'))} |")
    L.append("")
    return L


PRIMARY = [("a", "common"), ("d", "all"), ("f", "all")]
PRIMARY_TABLES = ("struct_v2", "namefam20")
PRIMARY_METRICS = ("top1", "top5")
_CON = {c[0]: c for c in CONTRASTS}


def primary_rows(tabs, excl=None):
    """The 12 primary rows: dicts with the full result and the robustness result (None, or 'n/a' when excl is None)."""
    rows = []
    for key in PRIMARY_TABLES:
        for cid, sn in PRIMARY:
            _, A, B, _ = _CON[cid]
            for m in PRIMARY_METRICS:
                tab = tabs.get(key)
                full = _contrast(tab, A, B, "pom", m, SUBSETS[sn]) if tab else None
                rob = "n/a" if excl is None else (_contrast(tab, A, B, "pom", m, SUBSETS[sn], excl=excl) if tab else None)
                rows.append(dict(key=key, cid=cid, A=A, B=B, subset=sn, metric=m, full=full, rob=rob))
    return rows


def struct_s0_test(splits):
    """mol_ids of the struct_s0 test set, or None when the struct split file is not supplied."""
    if not splits or "struct" not in splits:
        return None
    d = splits["struct"]
    return set(d.loc[(d["struct_s0"] == "test").to_numpy(), "mol_id"])


def _ci(lo, hi):
    return f"[{_fb(lo)}, {_fb(hi)}]"


def _section0(tabs, excl):
    L = ["## 0. Primary family\n",
         "The primary family is fixed here: contrast a (base_A_mean vs letters_name) on the common subset, plus contrasts d "
         "(letters_name+base_A_mean vs letters_name@named) and f (letters_name+base_A_mean vs letters_name+rand_A_mean) on the all subset. "
         "Target pom; metrics top1 and top5; tables struct v2 and namefam20. That is 12 rows. Every other contrast in this file is exploratory.\n",
         "The robustness verdict applies the same two-CI rule with the struct_s0 test molecules removed from every split (from both A and B); "
         "it is n/a when no struct split file is supplied. Ranks are not recomputed after the removal.\n",
         "| table | contrast | subset | metric | mean | hier CI | cluster CI | verdict | robustness verdict |\n|---|---|---|---|---|---|---|---|---|"]
    for r in primary_rows(tabs, excl):
        f, rb = r["full"], r["rob"]
        rob = rb if isinstance(rb, str) else ("n/a" if rb is None else rb["verdict"])
        lab = f"{r['cid']}. {r['A']} vs {r['B']}"
        if f is None:
            L.append(f"| {TABLE_KEYS[r['key']][0]} | {lab} | {r['subset']} | {r['metric']} | n/a | n/a | n/a | n/a | {rob} |")
        else:
            L.append(f"| {TABLE_KEYS[r['key']][0]} | {lab} | {r['subset']} | {r['metric']} | {_fmt(f['mean'])} | {_ci(f['lo'], f['hi'])} | "
                     f"{_ci(f['lo_clu'], f['hi_clu'])} | {f['verdict']} | {rob} |")
    L.append("")
    return L


def _idx(df, prefix):
    return sorted(int(c[len(prefix):]) for c in df.columns if re.fullmatch(prefix + r"\d+", c))


def _test_sets(df, prefix):
    """{seed index: set of test mol_ids} for the columns <prefix><i> (NaN, i.e. unnamed, is never test)."""
    d = df.set_index("mol_id") if "mol_id" in df.columns else df
    return {i: set(d.index[(d[f"{prefix}{i}"] == "test").to_numpy()]) for i in _idx(df, prefix)}


def _jac(a, b):
    return len(a & b) / len(a | b)


def split_facts(splits):
    """Markdown lines about split overlap, computed from the split files themselves."""
    L = []
    if "namefam_v1" in splits and "namefam_v2" in splits:
        v1 = _test_sets(splits["namefam_v1"], "namefam_s"); v2 = _test_sets(splits["namefam_v2"], "namefam_s")
        L.append("- v1 vs v2 namefam test-set Jaccard per seed: " + ", ".join(f"s{i} {_jac(v1[i], v2[i]):.3f}" for i in sorted(set(v1) & set(v2))))
    if "struct" in splits:
        st = _test_sets(splits["struct"], "struct_s")
        L.append("- struct_s1..s4 test overlap with struct_s0 test (fraction of each split's test also in struct_s0 test): " +
                 ", ".join(f"s{i} {len(st[i] & st[0]) / len(st[i]):.3f}" for i in sorted(st) if i > 0))
    if "namefam20" in splits:
        ts = list(_test_sets(splits["namefam20"], "namefam20_s").values())
        pj = [_jac(a, b) for a, b in itertools.combinations(ts, 2)]
        L.append(f"- mean pairwise Jaccard of the {len(ts)} namefam20 test sets: {np.mean(pj):.3f} (min {min(pj):.3f}, max {max(pj):.3f}, {len(pj)} pairs)")
    return "\n".join(L) if L else "- no split files supplied"


def _section4(splits):
    L = ["## 4. Split overlap facts\n"]
    L.append(split_facts(splits) if splits else "- not computed (no split files supplied)")
    L.append("")
    return L


LEGEND = ("Each cell is the two-CI verdict for A minus B: + A better, - B better, 0 no reliable difference "
          "(rank_pct: lower is better, already accounted for in the symbol).")
DESC = "Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons."
_SYM = {"A better": "+", "B better": "-", "no reliable difference": "0"}


def _symbol(r):
    """Grid symbol of a paired_delta result (None: the table or feature set is absent, shown as pending)."""
    return "pending" if r is None else _SYM[r["verdict"]]


def agreement_grid(rows, row_keys, label):
    """Markdown table, one row per row key, one column per (target, metric); rows maps (row_key, tg, metric) to a result dict or None."""
    cols = [(tg, m) for tg in ("pom", "iso") for m in METRICS]
    L = ["| row | " + " | ".join(f"{tg} {m}" for tg, m in cols) + " |", "|---|" + "---|" * len(cols)]
    for k in row_keys:
        L.append(f"| {label(k)} | " + " | ".join(_symbol(rows.get((k, tg, m))) for tg, m in cols) + " |")
    return L


def _section5(tabs, res):
    L = ["## 5. Agreement grid (descriptive)\n", DESC + "\n", LEGEND + "\n",
         "The pom top1 and top5 cells of the primary contrasts repeat section 0, which is authoritative and also carries the robustness verdict.\n"]
    keys = [(cid, sn) for cid, A, B, subs in CONTRASTS for sn in subs]
    lab = {(cid, sn): f"{cid}. {A} vs {B} ({sn})" for cid, A, B, subs in CONTRASTS for sn in subs}
    for key in tabs:
        L.append(f"### {TABLE_KEYS[key][0]}\n")
        rows = {((cid, sn), tg, m): res.get((key, cid, tg, sn, m))
                for cid, sn in keys for tg in ("pom", "iso") for m in METRICS}
        L += agreement_grid(rows, keys, lambda k: lab[k])
        L.append("")
    return L


def build(tables, best, splits=None, exclude_ids=None):
    unknown = set(tables) - set(TABLE_KEYS)
    assert not unknown, f"unknown table keys {unknown}"
    tabs = {k: _Table(k, tables[k], best[k]) for k in TABLE_KEYS if k in tables}
    res = _compute_contrasts(tabs)
    excl = exclude_ids if exclude_ids is not None else struct_s0_test(splits)
    L = ["# Stage 1f conclusions\n",
         "Verdicts require two 95% percentile bootstrap intervals to exclude zero: a split-then-query bootstrap and a molecule-cluster bootstrap that resamples molecules shared across overlapping splits with fitted models held fixed. Intervals are per contrast, not adjusted for the number of contrasts, and conditional on this molecule set.\n",
         "On overlapping split sets (namefam20) the hier CI and mol CI columns are not valid on their own; cite only the verdict column. Ranks are conditional on each split's candidate set of test molecules.\n",
         "Tables present: " + ", ".join(TABLE_KEYS[k][0] for k in tabs) + "; absent: " +
         (", ".join(TABLE_KEYS[k][0] for k in TABLE_KEYS if k not in tabs) or "none") + " (n/a cells).\n"]
    return "\n".join(L + _section0(tabs, excl) + _section1(tabs) + _section2(tabs, res) + _section3(tabs, res) + _section4(splits) + _section5(tabs, res))


# table key -> (split-file key, v1 name type?, equality check against the split's test set?)
INPUT_SPEC = {"struct_v1": ("struct", True, False), "struct_v2": ("struct", False, False),
              "namefam_v1": ("namefam_v1", True, True), "namefam_v2_v1splits": ("namefam_v1", False, True),
              "namefam_v2": ("namefam_v2", False, True), "namefam20": ("namefam20", False, True)}


def require_files(files):
    """Raise FileNotFoundError listing every missing per-query table."""
    missing = {k: p for k, p in files.items() if not os.path.exists(p)}
    if missing:
        raise FileNotFoundError("missing per-query tables: " + ", ".join(f"{k} ({p})" for k, p in missing.items()))


def check_inputs(tables, splits, mols):
    """Assert the per-query tables agree with the split files and the molecule table.
    Per table, split and config (feature_set, method, k, target, layer): mol_ids are a subset of the split's test set; for namefam sets
    they equal that test set intersected with the config's molecule universe (its mol_ids over all splits). Each row's name_type equals
    molecules.name_type (v2 tables) or molecules.name_type_v1 (v1 tables); null equals null."""
    mt = mols.set_index("mol_id")
    for key, df in tables.items():
        skey, v1, equal = INPUT_SPEC[key]
        sp = splits[skey]
        sp = sp.set_index("mol_id") if "mol_id" in sp.columns else sp
        test = {}
        for s in df["split"].unique():
            col = s.replace("namefam_v1_s", "namefam_s") if key == "namefam_v2_v1splits" else s
            test[s] = set(sp.index[(sp[col] == "test").to_numpy()])
        cfg = ["feature_set", "method", "k", "target", "layer"]
        for c, g in df.groupby(cfg, dropna=False, sort=False):
            universe = set(g["mol_id"])
            for s, gs in g.groupby("split", sort=False):
                ids = set(gs["mol_id"])
                assert len(ids) == len(gs), f"{key} {c} {s}: duplicate mol_id"
                assert ids <= test[s], f"{key} {c} {s}: {len(ids - test[s])} mol_ids outside the split's test set"
                if equal:
                    want = test[s] & universe
                    assert ids == want, f"{key} {c} {s}: {len(want - ids)} test molecules of the config's universe are missing"
        want = mt.loc[df["mol_id"].to_numpy(), "name_type_v1" if v1 else "name_type"].to_numpy(dtype=object)
        got = df["name_type"].to_numpy(dtype=object)
        bad = ~((pd.isna(want) & pd.isna(got)) | (want == got))
        assert not bad.any(), f"{key}: {int(bad.sum())} rows with name_type differing from molecules.{'name_type_v1' if v1 else 'name_type'}"


def main():
    from common_s1 import ROOT, RES, guard_write
    R1, R2 = f"{ROOT}/results", RES
    files = {"struct_v1": f"{R1}/s1c_perquery.parquet", "struct_v2": f"{R2}/s1c_perquery.parquet",
             "namefam_v1": f"{R1}/s1d_perquery.parquet", "namefam_v2_v1splits": f"{R2}/s1d_v1splits_perquery.parquet",
             "namefam_v2": f"{R2}/s1d_perquery.parquet", "namefam20": f"{R2}/s1d20_perquery.parquet"}
    b1, b2 = json.load(open(f"{R1}/s1b_best_layers.json")), json.load(open(f"{R2}/s1b_best_layers.json"))
    require_files(files)
    tables = {k: pd.read_parquet(p) for k, p in files.items()}
    best = {k: (b1 if k.endswith("_v1") else b2) for k in tables}
    sp = {"struct": f"{ROOT}/data/processed/splits.parquet", "namefam_v1": f"{ROOT}/data/processed/splits_namefam.parquet",
          "namefam_v2": f"{ROOT}/data/processed_v2/splits_namefam.parquet", "namefam20": f"{ROOT}/data/processed_v2/splits_namefam20.parquet"}
    splits = {k: pd.read_parquet(p) for k, p in sp.items()}
    check_inputs(tables, splits, pd.read_parquet(f"{ROOT}/data/processed_v2/molecules.parquet"))
    out = guard_write(f"{R2}/s1f_conclusions.md")
    text = build(tables, best, splits)
    assert chr(0x2014) not in text
    open(out, "w").write(text)
    print("wrote", out)


if __name__ == "__main__":
    main()
