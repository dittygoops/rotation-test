"""Stage 1f unit tests: write guard, strict v2 reads, ms5/cnt5 formatting, name_type parity with stage 0.
Run: .venv-llm/bin/python -I src/test_s1f.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["RT_VERSION"] = "v2"
import numpy as np
import common_s1
from common_s1 import *


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def test_guard_write():
    for bad in (f"{ROOT}/results/x.md", f"{ROOT}/data/features/a.npy", f"{ROOT}/data/processed/a.parquet"):
        assert raises(RuntimeError, guard_write, bad), bad
    ok = f"{ROOT}/results/v2/x.md"
    assert guard_write(ok) == ok


def test_pread_strict():
    old = common_s1.PROC
    try:
        with tempfile.TemporaryDirectory() as d:
            common_s1.PROC = d
            for n in sorted(REQUIRE_V2):
                assert raises(FileNotFoundError, common_s1.pread, n), n
            assert common_s1.pread("splits.parquet") == f"{PROC_V1}/splits.parquet"
    finally:
        common_s1.PROC = old
    assert common_s1.pread("molecules.parquet") == f"{common_s1.PROC}/molecules.parquet"


def test_ms5_cnt5():
    assert ms5([9, 1, 2, 3, 4]).startswith("2.500 ± 1.291 [5-split 3.800]"), ms5([9, 1, 2, 3, 4])
    assert ms5([1, 2, 3]) == "2.000 ± 1.000"
    assert cnt5([-1, 1, 1, -1, 1]) == "3/4 (3/5)"
    assert cnt5(np.array([1, -1, -1, -1, -1]), better=lambda x: x < 0) == "4/4 (4/5)"


def test_name_type_parity():
    m = pd.read_parquet(f"{PROC}/molecules.parquet")
    m = m[m["name"].notna()]
    assert len(m) > 1000
    bad = [(n, a, b) for n, a, b in zip(m["name"], m["name"].map(name_type), m["name_type_v1"]) if a != b]
    assert not bad, bad[:5]


def test_leading_stereo():
    for n in ["(+)-menthone", "(e)-beta-ocimene", "(-)-alpha-copaene", "(1r,2s)-menthol", "(+-)-cashmeran"]:
        assert name_type_v2f(n) == "common", n
    for n in ["(2-methylpropyl)-benzene", "(e)-2-hexenal", "ethyl (e)-2-butenoate"]:
        assert name_type_v2f(n) == "systematic", n
    assert strip_leading_stereo("vanillin") == "vanillin"
    assert strip_leading_stereo("(+)-menthone") == "menthone"
    assert strip_leading_stereo("(2-methylpropyl)-benzene") == "(2-methylpropyl)-benzene"
    assert name_type_v2f(None) is None and name_type_v2f("") is None
    # documented under-stripping: these tails are kept by clean_prompt_name
    assert clean_prompt_name("4-methyl-2-phenyl-2-pentenal, (e)+(z)") == "4-methyl-2-phenyl-2-pentenal, (e)+(z)"
    assert clean_prompt_name("x, (1s-(1alpha,3aalpha))-") == "x, (1s-(1alpha,3aalpha))-"


def test_group_split_stable():
    from s1d_splits import group_split_stable, group_split
    rng = np.random.RandomState(0)
    sizes = []
    while sum(sizes) < 3100:
        sizes.append(int(rng.geometric(0.4)))
    sizes.append(1900)
    labels = np.repeat(np.arange(len(sizes)), sizes)
    N = len(labels)
    assert N >= 5000
    perm = rng.permutation(N); labels = labels[perm]
    big = labels == len(sizes) - 1
    a = group_split_stable(labels, 3, N)
    assert (a == group_split_stable(labels, 3, N)).all()
    # every group wholly train or wholly test
    for g in np.unique(labels):
        v = a[labels == g]
        assert v.all() or not v.any()
    # test fraction and the giant group
    jac_s, jac_o = [], []
    small = [g for g in np.unique(labels) if (labels == g).sum() <= 3]
    g1, g2 = rng.choice(small, 2, replace=False)
    labels2 = labels.copy(); labels2[labels2 == g2] = g1
    for s in range(20):
        t = group_split_stable(labels, s, N)
        assert 0.19 * N <= t.sum() <= 0.221 * N, (s, t.sum() / N)
        assert not t[big].any()
        t2 = group_split_stable(labels2, s, N)
        jac_s.append((t & t2).sum() / (t | t2).sum())
        o, o2 = group_split(labels, s, N), group_split(labels2, s, N)
        jac_o.append((o & o2).sum() / (o | o2).sum())
    print(f"  stability mean Jaccard stable {np.mean(jac_s):.3f} old group_split {np.mean(jac_o):.3f}")
    assert np.mean(jac_s) >= 0.9, np.mean(jac_s)

def _frames(rng, n=300, splits=("s0", "s1", "s2", "s3"), kind="better"):
    import pandas as pd
    pa, pb = [], []
    for sp in splits:
        rb = rng.integers(1, 60, n).astype(float)
        if kind == "better":
            ra = np.where(rb > 1, rb - 1, rb)
        elif kind == "same":
            ra = rb.copy()
        else:
            ra = rng.integers(1, 60, n).astype(float)
        base = dict(split=sp, mol_id=np.arange(n), name_type="named", jac_nn=0.0)
        pa.append(pd.DataFrame(base | {"rank": ra}))
        pb.append(pd.DataFrame(base | {"rank": rb}))
    return pd.concat(pa, ignore_index=True), pd.concat(pb, ignore_index=True)


def test_paired_delta():
    from s1f_stats import paired_delta
    sp = ["s0", "s1", "s2", "s3"]
    rng = np.random.default_rng(0)
    pa, pb = _frames(rng, kind="better")
    for m in ("top1", "rank_pct"):
        r = paired_delta(pa, pb, m, sp)
        assert r["verdict"] == "A better", (m, r)
        assert r["lo"] <= r["mean"] <= r["hi"], r
    assert paired_delta(pa, pb, "rank_pct", sp)["mean"] < 0
    assert paired_delta(pa, pb, "top1", sp)["n_better"] == 4
    pa, pb = _frames(rng, kind="same")
    r = paired_delta(pa, pb, "top1", sp)
    assert r["mean"] == 0 and r["verdict"] == "no reliable difference", r
    # pure noise: 95% interval coverage over 20 seeds
    ok = 0
    for seed in range(1, 21):
        pa, pb = _frames(np.random.default_rng(seed), kind="noise")
        r = paired_delta(pa, pb, "top5", sp, seed=seed)
        assert r["lo"] <= r["mean"] <= r["hi"], r
        ok += r["verdict"] == "no reliable difference"
    print(f"  noise coverage {ok}/20")
    assert ok >= 17, ok
    # mismatched mol_id sets
    pa, pb = _frames(rng, kind="better")
    pa = pa.drop(pa.index[5])
    assert raises(ValueError, paired_delta, pa, pb, "top1", sp)
    # subset filter on name_type
    pa, pb = _frames(rng, kind="better")
    pa["name_type"] = pb["name_type"] = np.where(pa["mol_id"] < 100, "named", "other")
    r = paired_delta(pa, pb, "top1", sp, subset="named")
    assert r["n_splits"] == 4
    # independent recomputation of the subset (mol_id < 100) per-split top1 delta
    ra = pa[pa.mol_id < 100].groupby("split")["rank"].apply(lambda x: (x <= 1).mean())
    rb = pb[pb.mol_id < 100].groupby("split")["rank"].apply(lambda x: (x <= 1).mean())
    assert abs(r["mean"] - (ra - rb).mean()) < 1e-12
    assert abs(r["mean"] - paired_delta(pa, pb, "top1", sp)["mean"]) > 1e-4
    # zero-query subset must raise, never yield NaN verdicts
    assert raises(ValueError, paired_delta, pa, pb, "top1", sp, subset="missing")
    pa2 = pa.copy(); pb2 = pb.copy()
    for d in (pa2, pb2):
        d.loc[d.split == "s1", "name_type"] = "other"
    assert raises(ValueError, paired_delta, pa2, pb2, "top1", sp, subset="named")
    # duplicate mol_id within a split
    pa3 = pa.copy(); pa3.loc[pa3.index[1], "mol_id"] = pa3.loc[pa3.index[0], "mol_id"]
    assert raises(ValueError, paired_delta, pa3, pb, "top1", sp)
    # B better (swap roles), for both a higher-is-better and the rank_pct metric
    pa, pb = _frames(rng, kind="better")
    for m in ("top1", "rank_pct"):
        r = paired_delta(pb, pa, m, sp)
        assert r["verdict"] == "B better", (m, r)


def _const_frames(splits, n=300, p=0.3, seed=0, disjoint=False):
    """A beats B on a fixed 0/1 pattern. Overlapping: the same mol_ids and identical deltas in every split."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    win = rng.random(n) < p
    pa, pb = [], []
    for i, sp in enumerate(splits):
        if disjoint:
            win = np.random.default_rng(seed + 1 + i).random(n) < p
        ids = np.arange(n) + (i * n if disjoint else 0)
        base = dict(split=sp, mol_id=ids, name_type="common", jac_nn=0.0)
        pa.append(pd.DataFrame(base | {"rank": np.where(win, 1.0, 5.0)}))
        pb.append(pd.DataFrame(base | {"rank": np.full(n, 5.0)}))
    return pd.concat(pa, ignore_index=True), pd.concat(pb, ignore_index=True)


def test_cluster_overlap_widens():
    from s1f_stats import paired_delta
    sp = [f"s{i}" for i in range(20)]
    pa, pb = _const_frames(sp)
    r = paired_delta(pa, pb, "top1", sp)
    wc, wh = r["hi_clu"] - r["lo_clu"], r["hi"] - r["lo"]
    print(f"  overlap widths cluster {wc:.4f} hier {wh:.4f}")
    assert wc > 3 * wh, (wc, wh)


def test_cluster_disjoint_agrees():
    from s1f_stats import paired_delta
    sp = [f"s{i}" for i in range(8)]
    pa, pb = _const_frames(sp, disjoint=True)
    r = paired_delta(pa, pb, "top1", sp)
    wc, wm = r["hi_clu"] - r["lo_clu"], r["hi_mol"] - r["lo_mol"]
    print(f"  disjoint widths cluster {wc:.4f} mol {wm:.4f}")
    assert abs(wc - wm) / wm < 0.25, (wc, wm)


def test_verdict_needs_both_cis():
    import pandas as pd
    from s1f_stats import paired_delta, _verdict_both
    assert _verdict_both(0.01, 0.05, -0.01, 0.05) == "no reliable difference"
    assert _verdict_both(0.01, 0.05, 0.005, 0.06) == "A better"
    assert _verdict_both(-0.05, -0.01, -0.06, 0.01) == "no reliable difference"
    assert _verdict_both(-0.05, -0.01, -0.06, -0.005) == "B better"
    # end to end: 20 fully overlapping splits, 300 molecules, ~1.5% win rate (seed 4). Hier CI excludes 0, cluster CI does not.
    # The cluster lower bound is exactly 0 because about 13.5% of draws pick none of the 2 winning molecules: a structural
    # point mass at zero (P = (1 - 2/300)^300 ~ 0.135), not a coincidence.
    sp = [f"s{i}" for i in range(20)]
    pa, pb = _const_frames(sp, n=300, p=0.015, seed=4)
    r = paired_delta(pa, pb, "top1", sp)
    print(f"  mean {r['mean']:.4f} hier [{r['lo']:.4f},{r['hi']:.4f}] clu [{r['lo_clu']:.4f},{r['hi_clu']:.4f}] {r['verdict']}")
    assert r["lo"] > 0 and r["lo_clu"] <= 0, r
    assert r["verdict"] == "no reliable difference", r
    r2 = paired_delta(pb, pa, "top1", sp)   # swapped: B better would need both CIs
    assert r2["hi"] < 0 and r2["hi_clu"] >= 0 and r2["verdict"] == "no reliable difference", r2


def test_cluster_real_reference():
    import json, pandas as pd
    from s1f_stats import paired_delta
    R = f"{ROOT}/results/v2"
    q = pd.read_parquet(f"{R}/s1d20_perquery.parquet")
    B = json.load(open(f"{R}/s1b_best_layers.json"))
    splits = [f"namefam20_s{i}" for i in range(20)]
    a = q[(q.feature_set == "base_A_mean") & (q.target == "pom") & (q.method == "wproc") & (q.k == 256) &
          (q.layer == B["base_A_mean"]["wproc_pom"])]
    b = q[(q.feature_set == "letters_name") & (q.target == "pom") & (q.method == "wproc") & (q.k == 256)]
    r = paired_delta(a, b, "top1", splits, "common")
    print(f"  real mean {r['mean']:+.4f} clu [{r['lo_clu']:+.4f},{r['hi_clu']:+.4f}] hier [{r['lo']:+.4f},{r['hi']:+.4f}]")
    assert abs(r["mean"] - 0.0282) <= 0.0001, r["mean"]
    assert abs(r["lo_clu"] - 0.0049) <= 0.004 and abs(r["hi_clu"] - 0.0533) <= 0.004, r


def test_rank_pct_uses_full_n_test():
    import pandas as pd
    from s1f_stats import perq_values
    df = pd.DataFrame({"rank": [1.0, 3.0, 5.0, 11.0], "name_type": ["a", "b", "a", "b"], "jac_nn": [0.1, 0.2, 0.3, 0.4]})
    assert np.allclose(perq_values(df, "rank_pct"), [0, 2 / 3, 4 / 3, 10 / 3])
    assert np.allclose(perq_values(df, "rank_pct")[[0, 2]], [0, 4 / 3])
    assert np.allclose(perq_values(df, "nn_jaccard"), df.jac_nn)
    assert (perq_values(df, "top5") == [1, 1, 1, 0]).all()


def test_paired_delta_reproduces_s1b():
    import json
    import pandas as pd
    from s1f_stats import perq_values
    R = f"{ROOT}/results/v2"
    best = json.load(open(f"{R}/s1b_best_layers.json"))
    res = pd.read_csv(f"{R}/s1b_results.csv")
    pq = pd.read_parquet(f"{R}/s1c_perquery.parquet")
    worst = 0.0
    for fs in ("base_A_mean", "letters_name"):
        layer = best[fs]["wproc_pom"] if fs in best else None
        rs = res[(res.feature_set == fs) & (res.method == "wproc") & (res.control == "none") & (res.k == 256)
                 & (res.target == "pom") & (res.metric == "top1")]
        qs = pq[(pq.feature_set == fs) & (pq.method == "wproc") & (pq.k == 256) & (pq.target == "pom")]
        if fs == "letters_name":
            layer = None
        else:
            rs = rs[rs.layer == layer]; qs = qs[qs.layer == layer]
        for s in [f"struct_s{i}" for i in range(5)]:
            ref = rs[rs.split == s].value
            assert len(ref) == 1, (fs, s, len(ref))
            got = perq_values(qs[qs.split == s], "top1").mean()
            worst = max(worst, abs(got - ref.iloc[0]))
    print(f"  reproduction max abs diff {worst:.2e}")
    assert worst < 1e-9, worst


def _synth(shift, splits=("x_s1", "x_s2"), n=60, seed=0):
    """Tiny per-query table (real schema): letters_name and base_A_mean (wproc k=256, layer 3 plus a decoy layer 5),
    ridge rows for the combination (k=512) and the @named base (k=256), both targets."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = []
    def add(fs, layer, method, k, tg, sp, mu):
        r = np.maximum(1, np.round(rng.exponential(mu, n))).astype(float)
        rows.append(pd.DataFrame(dict(feature_set=fs, run="r", layer=layer, target=tg, split=sp, k=k, method=method,
                                      mol_id=np.arange(n), name_type=np.where(np.arange(n) % 2 == 0, "common", "systematic"),
                                      rank=r, top1_id=0, jac_nn=rng.random(n), jac_top5_mean=0.0, max_letters_cos=0.5)))
    for sp in splits:
        for tg in ("pom", "iso"):
            add("letters_name", np.nan, "wproc", 256, tg, sp, 20.0)
            add("base_A_mean", 3.0, "wproc", 256, tg, sp, 20.0 / shift)
            add("base_A_mean", 5.0, "wproc", 256, tg, sp, 500.0)       # decoy layer, must not be used
            add("rand_A_mean", 3.0, "wproc", 256, tg, sp, 20.0)
            add("letters_name@named", np.nan, "ridge_concat", 256, tg, sp, 20.0)
            add("letters_name+base_A_mean", np.nan, "ridge_concat", 512, tg, sp, 20.0 / shift)
            add("letters_name+rand_A_mean", np.nan, "ridge_concat", 512, tg, sp, 20.0)
    return pd.concat(rows, ignore_index=True)


def test_report_smoke():
    import s1f_report
    best = {"base_A_mean": {"wproc_pom": 3, "wproc_iso": 3}, "rand_A_mean": {"wproc_pom": 3, "wproc_iso": 3}}
    tables = {"struct_v2": _synth(4.0, seed=1), "namefam_v2": _synth(4.0, seed=2), "namefam_v1": _synth(1.0, seed=3)}
    md = s1f_report.build(tables, {k: best for k in tables})
    for h in ("## 1.", "## 2.", "## 3.", "## 4."):
        assert h in md, h
    assert "A better" in md and "no reliable difference" in md
    assert "n/a" in md                                  # struct_v1, namefam20 etc. are absent
    assert "\u2014" not in md and "\u2013" not in md      # no dashes
    # the decoy layer (mean rank ~500) must not leak into the headline: top1 of base_A_mean stays well above that of a decoy
    assert " CHANGED |" in md and " same |" in md
    # _Table.get for an LLM set returns only rows at the best layer (the decoy layer 5 is excluded)
    tab = s1f_report._Table("struct_v2", tables["struct_v2"], best)
    g = tab.get("base_A_mean", "pom")
    assert set(g["layer"]) == {3.0} and len(g) > 0, g["layer"].unique()
    # missing feature set in a table gives n/a, not a crash
    t2 = {"namefam_v2": _synth(2.0)[lambda d: d.feature_set != "rand_A_mean"]}
    md2 = s1f_report.build(t2, {"namefam_v2": best})
    assert "n/a" in md2
    # mismatched mol_ids is a real data problem and raises
    bad = _synth(2.0); bad = bad[~((bad.feature_set == "letters_name") & (bad.mol_id == 0))]
    assert raises(ValueError, s1f_report.build, {"namefam_v2": bad}, {"namefam_v2": best})


def test_report_split_facts():
    import pandas as pd, s1f_report
    ids = np.arange(10)
    def sp(cols):
        return pd.DataFrame({"mol_id": ids, **cols})
    a = np.array(["test"] * 4 + ["train"] * 6); b = np.array(["test"] * 2 + ["train"] * 2 + ["test"] * 2 + ["train"] * 4)
    c = np.array([None] * 2 + ["test"] * 3 + ["train"] * 5)
    facts = s1f_report.split_facts({"struct": sp({"struct_s0": a, "struct_s1": b}),
                                    "namefam_v1": sp({"namefam_s0": a}), "namefam_v2": sp({"namefam_s0": b}),
                                    "namefam20": sp({"namefam20_s0": a, "namefam20_s1": b, "namefam20_s2": c})})
    assert "Jaccard" in facts and "0.333" in facts      # |a&b|=2, |a|b|=6 -> 1/3 (namefam v1 vs v2, seed 0)
    assert "0.500" in facts                             # struct_s1 test overlap with s0 test: 2 of 4 = 0.5 (of b's test 4)


def test_splitset_selection():
    import s1d_eval
    assert sorted(s1d_eval.SPLITSETS) == ["namefam", "namefam20", "namefam_v1"]
    cases = {"namefam": ("processed_v2/splits_namefam.parquet", [f"namefam_s{i}" for i in range(5)], "results/v2/s1d_perquery.parquet", "data/cache/v2/s1d_parts"),
             "namefam20": ("processed_v2/splits_namefam20.parquet", [f"namefam20_s{i}" for i in range(20)], "results/v2/s1d20_perquery.parquet", "data/cache/v2/s1d20_parts"),
             "namefam_v1": ("processed/splits_namefam.parquet", [f"namefam_v1_s{i}" for i in range(5)], "results/v2/s1d_v1splits_perquery.parquet", "data/cache/v2/s1d_v1splits_parts")}
    for name, (f, cols, out, parts) in cases.items():
        s1d_eval.select_splitset(name)
        assert s1d_eval.SPLITSETS[name][0]().endswith(f), name
        assert s1d_eval.NF == cols, name
        assert s1d_eval.OUT == f"{ROOT}/{out}" and s1d_eval.PARTS == f"{ROOT}/{parts}", name
        for c in cols:
            assert c in s1d_eval.s1e.splits.columns and s1d_eval.s1e.splits[c].notna().any(), c
    # v1 and v2 namefam columns coexist unambiguously after the v1 load
    sp = s1d_eval.s1e.splits
    assert "namefam_v1_s1" in sp.columns and "namefam_s1" in sp.columns


def _delta_frames(win_ids, n=60, splits=("x_s1", "x_s2")):
    """A beats B (rank 1 vs 50) on the molecules in win_ids only; identical elsewhere."""
    import pandas as pd
    pa, pb = [], []
    for sp in splits:
        base = dict(split=sp, mol_id=np.arange(n), name_type="common", jac_nn=0.0)
        win = np.isin(np.arange(n), list(win_ids))
        pa.append(pd.DataFrame(base | {"rank": np.where(win, 1.0, 50.0)}))
        pb.append(pd.DataFrame(base | {"rank": np.full(n, 50.0)}))
    return pd.concat(pa, ignore_index=True), pd.concat(pb, ignore_index=True)


def test_primary_section_and_exclusion():
    import pandas as pd, s1f_report
    best = {"base_A_mean": {"wproc_pom": 3, "wproc_iso": 3}, "rand_A_mean": {"wproc_pom": 3, "wproc_iso": 3}}
    tables = {"struct_v2": _synth(4.0, seed=1), "namefam_v2": _synth(4.0, seed=2)}
    md = s1f_report.build(tables, {k: best for k in tables})
    assert "## 0. Primary family" in md and md.index("## 0.") < md.index("## 1.")
    body = md.split("## 0.")[1].split("## 1.")[0]
    assert "other contrast in this file is exploratory" in body
    rows = [l for l in body.splitlines() if l.startswith("| struct v2 |") or l.startswith("| namefam20")]
    assert len(rows) == 12, len(rows)
    assert all(l.rstrip().endswith("| n/a |") for l in rows), rows[:2]       # no exclusion set: robustness is n/a
    # exclusion removes rows and changes the mean: A wins only on molecules 0..29
    sp = ["x_s1", "x_s2"]
    pa, pb = _delta_frames(range(30))
    full = s1f_report.paired_delta(pa, pb, "top1", sp)
    assert abs(full["mean"] - 0.5) < 1e-12
    pa2, pb2 = s1f_report._drop_mols(pa, set(range(30))), s1f_report._drop_mols(pb, set(range(30)))
    assert len(pa2) == len(pa) - 60 and set(pa2["mol_id"]) == set(range(30, 60))
    assert abs(s1f_report.paired_delta(pa2, pb2, "top1", sp)["mean"]) < 1e-12
    # through the report: tables built from synth frames, exclusion given by keyword and via splits["struct"]
    tab = s1f_report._Table("struct_v2", _synth(4.0, seed=1), best)
    r_full = s1f_report._contrast(tab, "base_A_mean", "letters_name", "pom", "top1", None)
    r_ex = s1f_report._contrast(tab, "base_A_mean", "letters_name", "pom", "top1", None, excl=set(range(0, 60, 2)))
    assert abs(r_full["mean"] - r_ex["mean"]) > 1e-6
    md2 = s1f_report.build(tables, {k: best for k in tables}, exclude_ids=set(range(0, 30)))
    body2 = md2.split("## 0.")[1].split("## 1.")[0]
    srows = [l for l in body2.splitlines() if l.startswith("| struct v2 |")]
    assert len(srows) == 6 and all(not l.rstrip().endswith("| n/a |") for l in srows), srows
    sp_df = pd.DataFrame({"mol_id": np.arange(60), "struct_s0": np.where(np.arange(60) < 30, "test", "train")})
    assert s1f_report.struct_s0_test({"struct": sp_df}) == set(range(30))


def _chk_frames():
    import pandas as pd
    ids = np.arange(10)
    mols = pd.DataFrame({"mol_id": ids, "name_type": ["common"] * 5 + [None] * 3 + ["systematic"] * 2,
                         "name_type_v1": ["systematic"] * 5 + [None] * 3 + ["common"] * 2})
    spl = pd.DataFrame({"mol_id": ids, "namefam_s1": ["test"] * 4 + ["train"] * 6, "namefam_s2": ["train"] * 6 + ["test"] * 4})
    rows = []
    for s, t in (("namefam_s1", ids[:4]), ("namefam_s2", ids[6:])):
        rows.append(pd.DataFrame(dict(feature_set="f", layer=-1, target="pom", split=s, k=256, method="wproc", mol_id=t,
                                      name_type=mols.set_index("mol_id").loc[t, "name_type"].to_numpy())))
    return pd.concat(rows, ignore_index=True), spl, mols


def test_check_inputs():
    import pandas as pd, s1f_report
    q, spl, mols = _chk_frames()
    s1f_report.check_inputs({"namefam_v2": q}, {"namefam_v2": spl}, mols)          # consistent, null name_type is fine
    # stray mol_id: 9 is not in split s1's test set
    bad = q.copy(); bad.loc[bad.index[0], "mol_id"] = 9
    assert raises(AssertionError, s1f_report.check_inputs, {"namefam_v2": bad}, {"namefam_v2": spl}, mols)
    # a test molecule of the config's universe missing from a split (equality check)
    # (mol 1 is a test molecule of s2 as well, so it is in the config's universe but missing from s1)
    spl2 = spl.copy(); spl2.loc[1, "namefam_s2"] = "test"
    q_ok = pd.concat([q, q[q.split == "namefam_s2"].iloc[:1].assign(mol_id=1, name_type="common")], ignore_index=True)
    s1f_report.check_inputs({"namefam_v2": q_ok}, {"namefam_v2": spl2}, mols.assign(name_type=lambda d: d.name_type))
    miss = q_ok.drop(q_ok.index[1])
    assert raises(AssertionError, s1f_report.check_inputs, {"namefam_v2": miss}, {"namefam_v2": spl2}, mols)
    # wrong name_type
    wrong = q.copy(); wrong["name_type"] = wrong["name_type"].astype(object); wrong.loc[wrong.index[0], "name_type"] = "systematic"
    assert raises(AssertionError, s1f_report.check_inputs, {"namefam_v2": wrong}, {"namefam_v2": spl}, mols)
    # v1 tables compare against name_type_v1
    assert raises(AssertionError, s1f_report.check_inputs, {"namefam_v1": q}, {"namefam_v1": spl}, mols)
    # v2-on-v1-splits table: split names namefam_v1_sX map to namefam_sX columns of the v1 split file
    q2 = q.copy(); q2["split"] = q2["split"].str.replace("namefam_", "namefam_v1_")
    s1f_report.check_inputs({"namefam_v2_v1splits": q2}, {"namefam_v1": spl}, mols)
    # missing tables raise FileNotFoundError, naming them
    try:
        s1f_report.require_files({"a": "/nonexistent/a.parquet", "b": __file__})
        assert False
    except FileNotFoundError as e:
        assert "a" in str(e) and "/nonexistent/a.parquet" in str(e)


def test_wording():
    import s1f_report
    md = s1f_report.build({"struct_v2": _synth(4.0, seed=1)}, {"struct_v2": {"base_A_mean": {"wproc_pom": 3, "wproc_iso": 3}, "rand_A_mean": {"wproc_pom": 3, "wproc_iso": 3}}})
    for t in ("Verdicts require two 95% percentile bootstrap intervals to exclude zero: a split-then-query bootstrap and a molecule-cluster bootstrap",
              "Intervals are per contrast, not adjusted for the number of contrasts, and conditional on this molecule set.",
              "cite only the verdict column. Ranks are conditional on each split's candidate set of test molecules.",
              "CHANGED compares verdict categories and is not a test of a difference between versions"):
        assert t in md, t
    assert "\u2014" not in md


def test_symbol():
    import s1f_report
    assert s1f_report._symbol(None) == "pending"
    assert s1f_report._symbol({"verdict": "A better"}) == "+"
    assert s1f_report._symbol({"verdict": "B better"}) == "-"
    assert s1f_report._symbol({"verdict": "no reliable difference"}) == "0"


def test_agreement_grid_shape_and_rank_direction():
    import pandas as pd
    import s1f_report, s1f_stats
    rows = {}
    for tg in ("pom", "iso"):
        for m in ("top1", "top5", "rank_pct", "nn_jaccard"):
            rows[("x", tg, m)] = {"verdict": "A better"}
    L = s1f_report.agreement_grid(rows, ["x"], lambda k: "a. A vs B")
    assert L[0].count("|") == 10 and "pom rank_pct" in L[0] and "iso nn_jaccard" in L[0]
    assert L[2] == "| a. A vs B | + | + | + | + | + | + | + | + |"
    # real direction: A ranks all 1, B ranks all 20, so A has the lower rank_pct and must show +
    splits = ["x_s1", "x_s2"]
    def fr(rank):
        return pd.concat([pd.DataFrame(dict(split=sp, mol_id=np.arange(30), name_type="common", rank=float(rank),
                                            jac_nn=0.5, top1_id=0)) for sp in splits], ignore_index=True)
    r = s1f_stats.paired_delta(fr(1), fr(20), "rank_pct", splits)
    assert s1f_report._symbol(r) == "+", r
    r2 = s1f_stats.paired_delta(fr(20), fr(1), "rank_pct", splits)
    assert s1f_report._symbol(r2) == "-", r2


def test_section5_in_build():
    import s1f_report
    best = {"struct_v2": {"base_A_mean": {"wproc_pom": 3, "wproc_iso": 3}, "rand_A_mean": {"wproc_pom": 3, "wproc_iso": 3}}}
    md = s1f_report.build({"struct_v2": _synth(4.0, seed=1)}, best)
    assert "## 5. Agreement grid (descriptive)" in md
    assert s1f_report.DESC in md and s1f_report.LEGEND in md
    assert "\u2014" not in md


def test_section5_missing_res_is_pending():
    import s1f_report
    L = s1f_report._section5({"struct_v2": None}, {})
    grid = [l for l in L if l.startswith("| ") and "pom top1" not in l and "---" not in l]
    assert grid and all("pending" in l for l in grid)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
    print("ALL STAGE 1F TESTS PASSED")
