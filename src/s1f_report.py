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


def _contrast(tab, A, B, tg, metric, subset):
    pa, pb = tab.get(A, tg), tab.get(B, tg)
    if pa is None or pb is None:
        return None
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
         "Mean is the raw A minus B over the splits (for rank_pct negative favours A). hier CI resamples splits then queries; mol CI resamples queries "
         "only; cluster CI resamples molecules (the independent unit, shared across overlapping splits) and recomputes every split's mean. "
         "Verdict rule: A better or B better only if the hierarchical CI and the cluster CI both exclude 0 on the same side; otherwise no reliable difference.\n"]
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
                            L.append(f"| {lab} | {tg} | {sn} | {m} | {_fmt(r['mean'])} | [{_fmt(r['lo'])}, {_fmt(r['hi'])}] | "
                                     f"[{_fmt(r['lo_mol'])}, {_fmt(r['hi_mol'])}] | [{_fmt(r['lo_clu'])}, {_fmt(r['hi_clu'])}] | {r['n_better']}/{r['n_splits']} | {r['verdict']} |")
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
         "(v1 vs v2 code on v2 splits).\n",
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


def build(tables, best, splits=None):
    unknown = set(tables) - set(TABLE_KEYS)
    assert not unknown, f"unknown table keys {unknown}"
    tabs = {k: _Table(k, tables[k], best[k]) for k in TABLE_KEYS if k in tables}
    res = _compute_contrasts(tabs)
    L = ["# Stage 1f conclusions\n",
         "Verdict rule: for each contrast A minus B, A better or B better only if both the hierarchical CI and the molecule-cluster CI exclude 0 "
         "on the same side (rank_pct: lower is better); otherwise no reliable difference.\n",
         "Tables present: " + ", ".join(TABLE_KEYS[k][0] for k in tabs) + "; absent: " +
         (", ".join(TABLE_KEYS[k][0] for k in TABLE_KEYS if k not in tabs) or "none") + " (n/a cells).\n"]
    return "\n".join(L + _section1(tabs) + _section2(tabs, res) + _section3(tabs, res) + _section4(splits))


def main():
    from common_s1 import ROOT, RES, guard_write
    R1, R2 = f"{ROOT}/results", RES
    files = {"struct_v1": f"{R1}/s1c_perquery.parquet", "struct_v2": f"{R2}/s1c_perquery.parquet",
             "namefam_v1": f"{R1}/s1d_perquery.parquet", "namefam_v2_v1splits": f"{R2}/s1d_v1splits_perquery.parquet",
             "namefam_v2": f"{R2}/s1d_perquery.parquet", "namefam20": f"{R2}/s1d20_perquery.parquet"}
    b1, b2 = json.load(open(f"{R1}/s1b_best_layers.json")), json.load(open(f"{R2}/s1b_best_layers.json"))
    tables = {k: pd.read_parquet(p) for k, p in files.items() if os.path.exists(p)}
    best = {k: (b1 if k.endswith("_v1") else b2) for k in tables}
    sp = {"struct": f"{ROOT}/data/processed/splits.parquet", "namefam_v1": f"{ROOT}/data/processed/splits_namefam.parquet",
          "namefam_v2": f"{ROOT}/data/processed_v2/splits_namefam.parquet", "namefam20": f"{ROOT}/data/processed_v2/splits_namefam20.parquet"}
    splits = {k: pd.read_parquet(p) for k, p in sp.items()}
    out = guard_write(f"{R2}/s1f_conclusions.md")
    open(out, "w").write(build(tables, best, splits))
    print("wrote", out)


if __name__ == "__main__":
    main()
