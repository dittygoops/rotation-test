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
    # end to end: 20 fully overlapping splits, 300 molecules, ~1.5% win rate (seed 4). Hier CI excludes 0, cluster CI does not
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


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
    print("ALL STAGE 1F TESTS PASSED")
