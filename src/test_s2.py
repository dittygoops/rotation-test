"""Stage 2 task 1 tests: registry, fp16 cast check, name span rule, torch extractor reproduces base_A_mean.
Run: .venv-llm/bin/python -I src/test_s2.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common_s1 import *
import common_s2
from common_s2 import RUNS, to_fp16_checked, name_span, feat_paths

REVS = {
    "base_A_mean": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "rand_A_mean": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "q1p5b_bf16_mean": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "q0p5b_mean": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "q0p5b_rand_mean": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "q3b_bf16_mean": ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"),
    "q3b_rand_bf16_mean": ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"),
    "q1p5b_4bit_mean": ("mlx-community/Qwen2.5-1.5B-4bit", "df5d0cfe2b3cab6481bc34dd4474be883bfec031"),
    "q3b_4bit_mean": ("mlx-community/Qwen2.5-3B-4bit", "76ae31041917ee0ef78284988aca339694acb7e9"),
    "q7b_4bit_mean": ("mlx-community/Qwen2.5-7B-4bit", "fd815ff0a73b38d0fb29c00a57cca80fe778462c"),
    "q14b_4bit_mean": ("mlx-community/Qwen2.5-14B-4bit", "0f1738aed0547c024ae7bde3e017c041a255789f"),
}
KEYS = {"repo", "rev", "backend", "dtype", "init", "size", "ref", "rand"}


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def test_registry():
    assert set(RUNS) == set(REVS), set(RUNS) ^ set(REVS)
    for r, (repo, rev) in REVS.items():
        assert RUNS[r]["repo"] == repo and RUNS[r]["rev"] == rev, r
        assert set(RUNS[r]) == KEYS, r
        for k in ("ref", "rand"):
            v = RUNS[r][k]
            assert v is None or v in RUNS, (r, k, v)
    assert RUNS["q1p5b_bf16_mean"]["ref"] == "base_A_mean"
    assert RUNS["q1p5b_4bit_mean"]["ref"] == "base_A_mean"
    assert RUNS["q3b_4bit_mean"]["ref"] == "q3b_bf16_mean"
    assert RUNS["base_A_mean"]["ref"] is None and RUNS["base_A_mean"]["rand"] == "rand_A_mean"
    assert RUNS["rand_A_mean"]["init"] == "random" and RUNS["rand_A_mean"]["rand"] is None
    assert RUNS["q0p5b_mean"]["rand"] == "q0p5b_rand_mean"
    assert RUNS["q3b_bf16_mean"]["rand"] == "q3b_rand_bf16_mean"
    assert sum(1 for r in RUNS.values() if r["ref"]) == 3
    assert all(r["backend"] in ("hf", "mlx") and r["dtype"] in ("fp32", "bf16", "4bit") for r in RUNS.values())
    assert all(r["init"] in ("pretrained", "random") for r in RUNS.values())
    assert all(r["size"] in ("0.5B", "1.5B", "3B", "7B", "14B") for r in RUNS.values())


def test_fp16_checked():
    a = np.full((2, 3, 4), 1.5, np.float32)
    h, mx = to_fp16_checked(a)
    assert h.dtype == np.float16 and h.shape == a.shape and list(mx) == [1.5, 1.5, 1.5], mx
    b = a.copy(); b[1, 2, 3] = 7e4
    assert raises(OverflowError, to_fp16_checked, b)
    c = a.copy(); c[0, 0, 0] = np.nan
    assert raises(OverflowError, to_fp16_checked, c)


def _tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snap_path(*REVS["base_A_mean"]), trust_remote_code=False)


def test_name_span():
    tok = _tok()
    P, S = "The smell of ", " is"
    for name in ("vanillin", "ethyl butanoate", "(e)-2-hexenal"):
        text = P + name + S
        a, b = len(P), len(P) + len(name)
        offs = tok(text, return_offsets_mapping=True)["offset_mapping"]
        offs = [tuple(o) for o in offs]
        ref = [i for i, (s, e) in enumerate(offs) if e > s and s < b and e > a]  # rule of s1b_extract_mean.embed_mean
        got = name_span(offs, a, b)
        assert got == ref and len(got) >= 1, (name, got, ref)
    assert name_span([(0, 3), (3, 3), (3, 6), (6, 9)], 3, 6) == [2]


def test_extract_reproduces_base_A_mean():
    import s2_extract
    old = np.load(f"{FEAT}/base_A_mean.npy", mmap_mode="r")
    ids = np.load(f"{FEAT}/base_A_mean_mol_ids.npy")
    m = load_mols().set_index("mol_id")
    names = [m.loc[i, "prompt_name"] for i in ids[:20]]
    model, tok = s2_extract.load_model("base_A_mean", "mps")
    exp_shape = (20, model.config.num_hidden_layers + 1, model.config.hidden_size)
    arr, nsel = s2_extract.extract_names(model, tok, names, "mps")
    assert arr.shape == exp_shape == old[:20].shape, (arr.shape, exp_shape, old[:20].shape)
    new16, _ = to_fp16_checked(arr)
    assert np.allclose(new16.astype(np.float32), np.asarray(old[:20], np.float32), rtol=2e-3, atol=2e-3), \
        float(np.abs(new16.astype(np.float32) - np.asarray(old[:20], np.float32)).max())


def test_refuses_existing():
    import s2_extract
    assert raises(SystemExit, s2_extract.main, ["base_A_mean"])
    assert raises(SystemExit, s2_extract.main, ["rand_A_mean"])
    assert raises(SystemExit, s2_extract.main, ["q7b_4bit_mean"])  # mlx backend is not handled here


# ---------------- task 2: per-run evaluator ----------------
def test_best_layer():
    import s2_eval
    assert s2_eval.best_layer({0: .1, 3: .5, 5: .5}) == 3
    assert s2_eval.best_layer({4: .2, 1: .1}) == 4


def test_eval_any_shape():
    """A fake 3-layer, 8-dim feature set on 300 molecules: the struct_s0 sweep runs and n_layers is taken from the array (2)."""
    import tempfile, s2_eval
    ids = s2_eval.NAMED[:300]
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        np.save(f"{d}/fake.npy", rng.normal(size=(300, 3, 8)).astype(np.float16))
        np.save(f"{d}/fake_mol_ids.npy", ids)
        old = s2_eval.feat_paths
        s2_eval.feat_paths = lambda run: (f"{d}/{run}.npy", f"{d}/{run}_mol_ids.npy", f"{d}/{run}_meta.json")
        try:
            fs, n_layers = s2_eval.load_run_fs("fake")
            assert n_layers == 2 and fs.layers == [0, 1, 2], (n_layers, fs.layers)
            sc = s2_eval.layer_sweep(fs)
        finally:
            s2_eval.feat_paths = old
    assert set(sc) == {"pom", "iso"} and set(sc["pom"]) == {0, 1, 2} and set(sc["iso"]) == {0, 1, 2}, sc
    assert all(np.isfinite(v) for t in sc.values() for v in t.values())
    assert 0 <= s2_eval.best_layer(sc["pom"]) <= 2


def test_restrict_keeps_layer_axis():
    """File ids differ from NAMED (extra id), so _restrict takes the sub_fs path: layers must follow the array for 3, 25, 37 and 49 entries."""
    import tempfile, s2_eval
    extra = int(max(s2_eval.NAMED)) + 1
    assert extra not in set(s2_eval.NAMED)
    ids = np.array(list(s2_eval.NAMED[:300]) + [extra])
    rng = np.random.default_rng(1)
    for L in (3, 25, 37, 49):
        with tempfile.TemporaryDirectory() as d:
            np.save(f"{d}/fake.npy", rng.normal(size=(301, L, 4)).astype(np.float16))
            np.save(f"{d}/fake_mol_ids.npy", ids)
            old = s2_eval.feat_paths
            s2_eval.feat_paths = lambda run: (f"{d}/{run}.npy", f"{d}/{run}_mol_ids.npy", f"{d}/{run}_meta.json")
            try:
                fs, n_layers = s2_eval.load_run_fs("fake")
            finally:
                s2_eval.feat_paths = old
        assert n_layers == L - 1 and fs.layers == list(range(L)), (L, n_layers, len(fs.layers))
        assert len(fs.ids) == 300 and extra not in set(fs.ids) and len(fs.pos) == 300


def _srt(df):
    return df.sort_values(["split", "target", "mol_id"]).reset_index(drop=True)


def test_reproduces_stage1():
    if os.environ.get("S2_SLOW") != "1":
        return "SKIP test_reproduces_stage1 (set S2_SLOW=1)"
    import tempfile, json, s2_eval
    import pandas as pd
    with tempfile.TemporaryDirectory() as d:
        os.environ["S2_OUT"] = d
        try:
            s2_eval.main(["base_A_mean", "--tag", "repro"])
            mine = pd.read_parquet(f"{d}/s2/base_A_mean@repro_perquery.parquet")
            bl = json.load(open(f"{d}/s2_best_layers.json"))["base_A_mean@repro"]
        finally:
            del os.environ["S2_OUT"]
    ref_bl = json.load(open(f"{RES}/s1b_best_layers.json"))["base_A_mean"]
    assert bl["wproc_pom"] == ref_bl["wproc_pom"] and bl["wproc_iso"] == ref_bl["wproc_iso"] and bl["n_layers"] == 28, (bl, ref_bl)
    assert "rel_depth" in mine.columns
    s1c = pd.read_parquet(f"{RES}/s1c_perquery.parquet")
    s1d = pd.read_parquet(f"{RES}/s1d20_perquery.parquet")
    report = []
    def cmp(label, a, b):
        a, b = _srt(a), _srt(b)
        ok = len(a) == len(b) and len(a) > 0 and np.array_equal(a[["split", "target", "mol_id"]].values, b[["split", "target", "mol_id"]].values) \
            and np.array_equal(a["rank"].values, b["rank"].values)
        nbad = int((a["rank"].values != b["rank"].values).sum()) if len(a) == len(b) else -1
        report.append(f"REPRO {label}: mine {len(a)} rows, stage1 {len(b)} rows, rank mismatches {nbad}")
        assert ok, report[-1]
    for fs_name, method, ref_fs in (("base_A_mean", "wproc", "base_A_mean"), ("letters_name+base_A_mean", "ridge_concat", "letters_name+base_A_mean"),
                                    ("chem_fp+base_A_mean", "ridge_concat", "chem_fp+base_A_mean")):
        m = mine[(mine.feature_set == fs_name) & (mine.method == method)]
        for tag, ref, pref in (("struct", s1c, "struct_"), ("namefam20", s1d, "namefam20_")):
            a = m[m.split.str.startswith(pref)]
            b = ref[(ref.feature_set == ref_fs) & (ref.method == method) & ref.split.str.startswith(pref)]
            if method == "wproc":
                b = b[b.k == 256]
            if len(b) == 0:
                report.append(f"REPRO {fs_name} {tag}: no stage 1 rows, skipped"); continue
            cmp(f"{fs_name} {method} {tag}", a, b)
    print("\n".join(report))


def test_equivalent():
    import s2_compare
    row = dict(lo=-0.01, hi=0.019, lo_clu=-0.015, hi_clu=0.01)
    assert s2_compare.equivalent([row]) is True
    assert s2_compare.equivalent([dict(row, hi_clu=0.021)]) is False
    assert s2_compare.equivalent([dict(row, lo=-0.021)]) is False
    assert s2_compare.equivalent([row, dict(row, hi=0.03)]) is False
    assert raises(ValueError, s2_compare.equivalent, [])


def test_bridge_layers():
    import json
    bl = json.load(open(f"{RES}/s2_best_layers.json"))
    import s2_compare
    for cand, ref in s2_compare.bridges():
        df = pd.read_parquet(f"{RES}/s2/{cand}@bridge_perquery.parquet")
        w = df[df.method == "wproc"]
        assert len(w) > 0
        rg = df[df.method == "ridge_concat"]
        assert f"letters_name+{cand}" in set(rg.feature_set), (cand, set(rg.feature_set))
        for tgt, key in (("pom", "wproc_pom"), ("iso", "wproc_iso")):
            ls = set(w[w.target == tgt].layer)
            assert ls == {bl[ref][key]}, (cand, tgt, ls, bl[ref][key])


def test_layer_cosine():
    import s2_compare
    a = np.random.default_rng(0).normal(size=(7, 4, 5)).astype(np.float32)
    assert np.allclose(s2_compare.layer_cosine(a, a), 1.0, atol=1e-6)
    assert s2_compare.layer_cosine(a, a).shape == (4,)
    assert np.allclose(s2_compare.layer_cosine(a, -a), -1.0, atol=1e-6)


def _synth(run, fss, layers, seed, splits, n=24):
    """Small per-query frame: fss is a list of (feature_set, method, k, target)."""
    rng = np.random.default_rng(seed)
    rows = []
    for fs, method, k, tg in fss:
        for sp in splits:
            for m in range(n):
                rows.append(dict(feature_set=fs, run=run, layer=layers.get(tg, -1) if method == "wproc" and fs == run else -1, target=tg, split=sp,
                                 k=k, method=method, mol_id=m, name_type="common" if m % 2 == 0 else "systematic",
                                 rank=float(rng.integers(1, n + 1)), top1_id=0, jac_nn=float(rng.random()), jac_top5_mean=0.0,
                                 max_letters_cos=0.0, rel_depth=0.5))
    return pd.DataFrame(rows)


def _report_inputs():
    splits = ["struct_s1", "struct_s2", "namefam20_s0", "namefam20_s1"]
    tables = {"struct_v2": ["struct_s1", "struct_s2"], "namefam20": ["namefam20_s0", "namefam20_s1"]}
    lay = {"pom": 3, "iso": 4}
    def wp(r):
        return [(r, "wproc", 256, "pom"), (r, "wproc", 256, "iso")]
    def rg(r, b):
        return [(f"{b}+{r}", "ridge_concat", 512, "pom")]
    frames = {
        "base_A_mean": _synth("base_A_mean", wp("base_A_mean") + rg("base_A_mean", "letters_name") + rg("base_A_mean", "chem_fp"), lay, 1, splits),
        "rand_A_mean": _synth("rand_A_mean", wp("rand_A_mean") + rg("rand_A_mean", "letters_name"), lay, 2, splits),
        "mB": _synth("mB", wp("mB") + rg("mB", "letters_name") + rg("mB", "chem_fp"), lay, 3, splits),
        "_bases": _synth("_bases", [("letters_name", "wproc", 256, "pom"), ("letters_name", "wproc", 256, "iso"), ("chem_fp", "wproc", 256, "pom"),
                                     ("chem_fp", "wproc", 256, "iso"), ("letters_name@named", "ridge_concat", 256, "pom"),
                                     ("chem_fp@named", "ridge_concat", 256, "pom")], lay, 4, splits),
    }
    best = {r: {"wproc_pom": 3, "wproc_iso": 4, "n_layers": 12} for r in ("base_A_mean", "rand_A_mean", "mB")}
    runs = {"base_A_mean": dict(RUNS["base_A_mean"]), "mB": dict(RUNS["base_A_mean"], size="7B", dtype="4bit", rand=None),
            "mC": dict(RUNS["base_A_mean"], size="14B", dtype="4bit", rand=None)}
    bridges = {"q1p5b_bf16_mean": ("EQUIVALENT", None), "q1p5b_4bit_mean": ("pending", None), "q3b_4bit_mean": ("EQUIVALENT", None)}
    return frames, best, runs, bridges, tables


def test_report_build():
    import s2_report
    frames, best, runs, bridges, tables = _report_inputs()
    ladder = ["base_A_mean", "mB", "mC"]
    txt = s2_report.build(frames, best, bridges, ladder=ladder, runs=runs, tables=tables, exclude_ids={0, 1})
    for h in ("## 0. Primary family", "## 1. Scaling table", "## 2. Exploratory contrasts", "## 3. Precision bridges"):
        assert h in txt, h
    assert chr(0x2014) not in txt
    assert "f. letters_name+base_A_mean vs letters_name+rand_A_mean" in txt
    assert "f. letters_name+mB" not in txt and "f skipped for mB" in txt
    assert "h. mB vs base_A_mean" in txt and "h. base_A_mean vs base_A_mean" not in txt
    # mB is 4-bit and bridge 2 is pending: exploratory; the fp32 model is not
    assert "mB (exploratory)" in txt and "base_A_mean (exploratory)" not in txt
    assert "mC" in txt and "pending" in txt          # no frame for mC
    # bridge 1 failing marks q3b_bf16_mean exploratory
    assert s2_report.exploratory("q3b_bf16_mean", {**bridges, "q1p5b_bf16_mean": ("NOT EQUIVALENT", None)}, RUNS)
    assert not s2_report.exploratory("q3b_bf16_mean", bridges, RUNS)
    assert s2_report.exploratory("q14b_4bit_mean", bridges, RUNS) and not s2_report.exploratory("q0p5b_mean", bridges, RUNS)


def test_report_robustness_drops_molecules():
    import s2_report
    frames, best, runs, bridges, tables = _report_inputs()
    a = s2_report.build(frames, best, bridges, ladder=["base_A_mean", "mB"], runs=runs, tables=tables, exclude_ids=set())
    b = s2_report.build(frames, best, bridges, ladder=["base_A_mean", "mB"], runs=runs, tables=tables, exclude_ids=set(range(0, 12)))
    assert a != b

S0_BASELINE = [
    '| model | table | contrast | subset | metric | mean | hier CI | cluster CI | verdict | robustness verdict |',
    '| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | top1 | -0.0417 | [-0.1667, +0.0000] | [-0.1250, +0.0000] | no reliable difference | no reliable difference |',
    '| base_A_mean | struct v2 (s1..s4) | a. base_A_mean vs letters_name | common | top5 | -0.1250 | [-0.5417, +0.2917] | [-0.3333, +0.0833] | no reliable difference | no reliable difference |',
    '| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | top1 | +0.0000 | [-0.0833, +0.1042] | [-0.0833, +0.0833] | no reliable difference | no reliable difference |',
    '| base_A_mean | struct v2 (s1..s4) | d. letters_name+base_A_mean vs letters_name@named | all | top5 | +0.0208 | [-0.1667, +0.1667] | [-0.1250, +0.1875] | no reliable difference | no reliable difference |',
    '| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | top1 | -0.0208 | [-0.1042, +0.0833] | [-0.1042, +0.0625] | no reliable difference | no reliable difference |',
    '| base_A_mean | struct v2 (s1..s4) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | top5 | -0.0833 | [-0.2917, +0.1255] | [-0.2708, +0.1250] | no reliable difference | no reliable difference |',
    '| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | top1 | +0.0000 | [-0.1667, +0.1667] | [-0.1667, +0.1667] | no reliable difference | no reliable difference |',
    '| base_A_mean | namefam20 (s0..s19) | a. base_A_mean vs letters_name | common | top5 | +0.1250 | [-0.3333, +0.5833] | [-0.0844, +0.3750] | no reliable difference | no reliable difference |',
    '| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | top1 | -0.0833 | [-0.1667, -0.0208] | [-0.1667, -0.0208] | B better | B better |',
    '| base_A_mean | namefam20 (s0..s19) | d. letters_name+base_A_mean vs letters_name@named | all | top5 | -0.0833 | [-0.2708, +0.1042] | [-0.2917, +0.1042] | no reliable difference | no reliable difference |',
    '| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | top1 | -0.0417 | [-0.1042, +0.0000] | [-0.1042, +0.0000] | no reliable difference | no reliable difference |',
    '| base_A_mean | namefam20 (s0..s19) | f. letters_name+base_A_mean vs letters_name+rand_A_mean | all | top5 | +0.0625 | [-0.0833, +0.2083] | [-0.0833, +0.2083] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | struct v2 (s1..s4) | a. mB vs letters_name | common | top1 | +0.0417 | [-0.1250, +0.1667] | [-0.0833, +0.1667] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | struct v2 (s1..s4) | a. mB vs letters_name | common | top5 | -0.0833 | [-0.6250, +0.4167] | [-0.3333, +0.1667] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | struct v2 (s1..s4) | d. letters_name+mB vs letters_name@named | all | top1 | -0.0417 | [-0.1042, +0.0000] | [-0.1042, +0.0000] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | struct v2 (s1..s4) | d. letters_name+mB vs letters_name@named | all | top5 | -0.1667 | [-0.3542, +0.0000] | [-0.2708, -0.0417] | no reliable difference | B better |',
    '| mB (exploratory) | struct v2 (s1..s4) | h. mB vs base_A_mean | all | top1 | +0.0000 | [-0.0833, +0.0833] | [-0.0833, +0.0833] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | struct v2 (s1..s4) | h. mB vs base_A_mean | all | top5 | -0.0208 | [-0.1875, +0.1458] | [-0.1667, +0.1250] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | struct v2 (s1..s4) | h. mB vs base_A_mean | common | top1 | +0.0833 | [+0.0000, +0.2083] | [+0.0000, +0.2083] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | struct v2 (s1..s4) | h. mB vs base_A_mean | common | top5 | +0.0417 | [-0.1667, +0.2500] | [-0.1250, +0.2083] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | namefam20 (s0..s19) | a. mB vs letters_name | common | top1 | -0.0417 | [-0.2500, +0.1667] | [-0.1667, +0.0833] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | namefam20 (s0..s19) | a. mB vs letters_name | common | top5 | +0.1250 | [-0.2500, +0.5417] | [-0.0833, +0.3333] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | namefam20 (s0..s19) | d. letters_name+mB vs letters_name@named | all | top1 | -0.0417 | [-0.1458, +0.0625] | [-0.1458, +0.0833] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | namefam20 (s0..s19) | d. letters_name+mB vs letters_name@named | all | top5 | -0.1458 | [-0.3333, +0.0417] | [-0.3542, +0.0417] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | namefam20 (s0..s19) | h. mB vs base_A_mean | all | top1 | -0.0625 | [-0.2292, +0.0833] | [-0.1458, +0.0208] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | namefam20 (s0..s19) | h. mB vs base_A_mean | all | top5 | -0.0833 | [-0.2708, +0.1042] | [-0.2500, +0.1042] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | namefam20 (s0..s19) | h. mB vs base_A_mean | common | top1 | -0.0417 | [-0.2500, +0.1667] | [-0.1667, +0.0833] | no reliable difference | no reliable difference |',
    '| mB (exploratory) | namefam20 (s0..s19) | h. mB vs base_A_mean | common | top5 | +0.0000 | [-0.2917, +0.2917] | [-0.2917, +0.2500] | no reliable difference | no reliable difference |',
    '| mC (exploratory) | pending (no per-query file) | | | | | | | | |',
]


def test_pair_target():
    import s2_report
    frames, best, runs, bridges, tables = _report_inputs()
    frames["base_A_mean"] = pd.concat([frames["base_A_mean"], _synth("base_A_mean", [("letters_name+base_A_mean", "ridge_concat", 512, "iso")], {}, 9,
                                                                    ["struct_s1", "struct_s2", "namefam20_s0", "namefam20_s1"])])
    frames["_bases"] = pd.concat([frames["_bases"], _synth("_bases", [("letters_name@named", "ridge_concat", 256, "iso")], {}, 8,
                                                          ["struct_s1", "struct_s2", "namefam20_s0", "namefam20_s1"])])
    a, b, _ = s2_report._pair(frames, "d", "base_A_mean", runs, tg="iso")
    assert a is not None and b is not None and set(a["target"]) == {"iso"} and set(b["target"]) == {"iso"}
    a, b, _ = s2_report._pair(frames, "d", "base_A_mean", runs)
    assert set(a["target"]) == {"pom"} and set(b["target"]) == {"pom"}
    a, b, _ = s2_report._pair(frames, "a", "base_A_mean", runs, tg="iso")
    assert set(a["target"]) == {"iso"} and set(b["target"]) == {"iso"}
    frames["rand_A_mean"] = pd.concat([frames["rand_A_mean"], _synth("rand_A_mean", [("letters_name+rand_A_mean", "ridge_concat", 512, "iso")], {}, 7,
                                                                    ["struct_s1", "struct_s2", "namefam20_s0", "namefam20_s1"])])
    frames["base_A_mean"] = pd.concat([frames["base_A_mean"], _synth("base_A_mean", [("chem_fp+base_A_mean", "ridge_concat", 512, "iso")], {}, 6,
                                                                    ["struct_s1", "struct_s2", "namefam20_s0", "namefam20_s1"])])
    frames["_bases"] = pd.concat([frames["_bases"], _synth("_bases", [("chem_fp@named", "ridge_concat", 256, "iso")], {}, 5,
                                                          ["struct_s1", "struct_s2", "namefam20_s0", "namefam20_s1"])])
    for cid in ("f", "g"):
        a, b, _ = s2_report._pair(frames, cid, "base_A_mean", runs, tg="iso")
        assert a is not None and b is not None and set(a["target"]) == {"iso"} and set(b["target"]) == {"iso"}, cid


def test_rand_controls_need_frames():
    import s2_report
    frames, best, runs, bridges, tables = _report_inputs()
    assert s2_report._rand_controls(["base_A_mean", "mB"], runs, frames) == ["rand_A_mean"]
    assert s2_report._rand_controls(["base_A_mean"], runs, {k: v for k, v in frames.items() if k != "rand_A_mean"}) == []


def test_2b_missing_partner_is_pending():
    """A model whose own-frame is present but whose partner frame is absent shows pending (section 0 rule), never n/a."""
    import s2_report
    frames, best, runs, bridges, tables = _report_inputs()
    del frames["_bases"]
    txt = s2_report.build(frames, best, bridges, ladder=["base_A_mean"], runs=runs, tables=tables, exclude_ids={0})
    b2 = _sect(txt, "## 2b.", "## 2c.")
    lines = [l for l in b2.split("\n") if "a. base_A_mean vs letters_name" in l]
    assert lines and all("pending" in l and "n/a" not in l for l in lines)


def _bridge_fixture():
    """Synthetic bridge cand 'cA' vs ref 'rA': bridge files at the reference's layers (pom 3, iso 4); untagged files at each side's own layers."""
    import json, s2_compare
    sp = [f"struct_s{i}" for i in range(1, 5)] + [f"namefam20_s{i}" for i in range(20)]
    def fr(run, lay, seed):
        return _synth(run, [(run, "wproc", 256, "pom"), (run, "wproc", 256, "iso"), (f"letters_name+{run}", "ridge_concat", 512, "pom")], lay, seed, sp, n=12)
    bl = {"rA": {"wproc_pom": 3, "wproc_iso": 4}, "cA": {"wproc_pom": 5, "wproc_iso": 6}}
    files = dict(bridge_c=fr("cA", {"pom": 3, "iso": 4}, 1), bridge_r=fr("rA", {"pom": 3, "iso": 4}, 2),
                 own_c=fr("cA", {"pom": 5, "iso": 6}, 3), own_r=fr("rA", {"pom": 3, "iso": 4}, 2))
    return bl, files


def _write(d, files):
    paths = {}
    for k, df in files.items():
        paths[k] = f"{d}/{k}.parquet"
        df.to_parquet(paths[k])
    return paths


def test_own_layer_rows_and_disclosure():
    import tempfile, s2_compare
    bl, files = _bridge_fixture()
    with tempfile.TemporaryDirectory() as d:
        p = _write(d, files)
        rows = s2_compare._own_rows("cA", "rA", p["own_c"], p["own_r"], bl)
        assert len(rows) == 6 and {(r["target"], r["metric"]) for r in rows} == set(s2_compare.ROWS)
        wrong = {"rA": bl["rA"], "cA": {"wproc_pom": 3, "wproc_iso": 4}}      # cA's own frame sits at 5 and 6
        assert raises(AssertionError, s2_compare._own_rows, "cA", "rA", p["own_c"], p["own_r"], wrong)
    txt = s2_compare.disclosure(bl, {"cA": "mlx.core.float16"}, pairs=[("cA", "rA")])
    assert "cA chose pom 5 and iso 6 against rA pom 3 and iso 4" in txt and "float16" in txt


def test_compare_pending_without_untagged():
    import tempfile, s2_compare
    bl, files = _bridge_fixture()
    with tempfile.TemporaryDirectory() as d:
        p = _write(d, files)
        for own in (None, (f"{d}/missing.parquet", p["own_r"])):
            v, worst, md = s2_compare.bridge_section("cA", "rA", bl, p["bridge_c"], p["bridge_r"], own, None)
            txt = "\n".join(md)
            assert "Information only: each side at its own chosen layers" in txt and "pending (missing per-query files)" in txt
        assert s2_compare.own_layer_rows("cA", "rA", {"rA": bl["rA"]}) is None       # best-layer entry missing for the candidate


def test_bridge_all_metrics_descriptive():
    import tempfile, s2_compare
    bl, files = _bridge_fixture()
    seen = []
    orig = s2_compare.equivalent
    def spy(rows, *a, **k):
        seen.append([(r["target"], r["metric"]) for r in rows])
        return orig(rows, *a, **k)
    s2_compare.equivalent = spy
    try:
        with tempfile.TemporaryDirectory() as d:
            p = _write(d, files)
            v, worst, md = s2_compare.bridge_section("cA", "rA", bl, p["bridge_c"], p["bridge_r"], (p["own_c"], p["own_r"]), None)
    finally:
        s2_compare.equivalent = orig
    assert seen == [[(t, m) for t, m in s2_compare.ROWS for _ in s2_compare.TABLES]] and len(seen[0]) == 6, seen
    txt = "\n".join(md)
    head = "### Information only: remaining metrics at the reference's layers (not part of the verdict)"
    assert head in txt
    blk = txt[txt.index(head):]
    blk = blk[:blk.index("### ", 5)] if "### " in blk[5:] else blk
    assert "rank_pct: lower is better" in blk
    from s1f_report import DESC
    assert DESC in blk
    for t, m in (("pom", "rank_pct"), ("pom", "nn_jaccard"), ("iso", "top1"), ("iso", "top5"), ("iso", "rank_pct")):
        assert f"| {t} | {m} |" in blk, (t, m)
    assert "| pom | top1 |" not in blk
    assert chr(0x2014) not in txt


def test_section3_descriptive_bridge_rows():
    import s2_report, s2_compare
    frames, best, runs, bridges, tables = _report_inputs()
    rows = [dict(target=t, metric=m, table="struct", mean=0.0, lo=-0.01, hi=0.01, lo_clu=-0.01, hi_clu=0.01, n_better=1, n_splits=4, verdict="no reliable difference") for t, m in s2_compare.DESC_ROWS]
    txt = s2_report.build(frames, best, {**bridges, "q1p5b_bf16_mean": ("EQUIVALENT", rows[:3])}, ladder=["base_A_mean"], runs=runs, tables=tables,
                          exclude_ids={0}, desc={"q1p5b_bf16_mean": rows})
    s3 = _sect(txt, "## 3.")
    assert "remaining metrics at the reference's layers (descriptive" in s3 and "rank_pct: lower is better" in s3
    assert "| iso | rank_pct |" in s3 and "| pom | nn_jaccard |" in s3
    assert _sect(txt, "## 3.").count("remaining metrics at the reference's layers") == 1


def _build_all(ladder):
    import s2_report
    frames, best, runs, bridges, tables = _report_inputs()
    return s2_report.build(frames, best, bridges, ladder=ladder, runs=runs, tables=tables, exclude_ids={0, 1})


def _sect(txt, a, b=None):
    i = txt.index(a)
    return txt[i:txt.index(b, i)] if b else txt[i:]


def test_report_all_metrics_sections():
    import s2_report
    txt = _build_all(["base_A_mean", "mB", "mC"])
    desc = "Descriptive, not part of the pre-registered primary family; intervals are nominal and not adjusted for the number of comparisons."
    for h in ("## 2b. All-metric contrasts (descriptive)", "## 2c. Agreement grid (descriptive)", "### Combinations (ridge_concat)"):
        assert h in txt, h
    assert desc in txt and "rank_pct: lower is better" in txt
    assert any(l.startswith("| model | size | precision | layer (rel) |") and "| top1 | top5 | rank_pct | nn_jaccard |" in l for l in txt.split("\n"))
    b2 = _sect(txt, "## 2b.", "## 2c.")
    assert any("| iso | rank_pct |" in l for l in b2.split("\n"))
    assert "Mean is raw A minus B; for rank_pct a negative mean favours A." in b2
    assert "rand_A_mean (random weights)" in _sect(txt, "## 1.", "### Combinations")
    assert desc in _sect(txt, "### Combinations", "## 2.")
    assert chr(0x2014) not in txt
    # 2c: every grid row has 8 symbol cells
    grid = [l for l in _sect(txt, "## 2c.", "## 3.").split("\n") if l.startswith("| ") and "pom top1" not in l]
    assert grid and all(len(l.split("|")) == 11 for l in grid), grid[:2]
    assert any("a. base_A_mean vs letters_name (systematic)" in l for l in grid)
    assert any("f. letters_name+base_A_mean vs letters_name+rand_A_mean" in l for l in grid)
    assert "f. letters_name+mB" not in txt
    # iso d/f/g use iso ridge frames; the synthetic ones have none, so those cells are pending, never n/a
    assert any("| iso | top1 | pending" in l for l in b2.split("\n") if "d. letters_name+base_A_mean" in l)


def test_report_pending_model_all_sections():
    txt = _build_all(["base_A_mean", "mC"])
    for a, b in (("## 1. ", "### Combinations"), ("### Combinations", "## 2. "), ("## 2b.", "## 2c."), ("## 2c.", "## 3.")):
        s = _sect(txt, a, b)
        assert any("mC" in l and "pending" in l for l in s.split("\n")), a
        assert not any("mC" in l and "n/a" in l for l in s.split("\n")), a


def test_primary_section_unchanged():
    txt = _build_all(["base_A_mean", "mB", "mC"])
    s0 = _sect(txt, "## 0.", "## 1.")
    assert [l for l in s0.split("\n") if l.startswith("| ")] == S0_BASELINE
    assert "Section 2b and the agreement grid in section 2c show every contrast on all four metrics and both targets." in s0


def test_reliable_sentence_and_desc_note():
    import s2_report, s2_compare
    base = dict(table="struct", mean=0.0, lo=-0.01, hi=0.01, lo_clu=-0.01, hi_clu=0.01, n_better=1, n_splits=4, verdict="no reliable difference")
    none = [dict(base, target="pom", metric="rank_pct"), dict(base, target="iso", metric="top1")]
    assert s2_compare.reliable_sentence(none) == "No descriptive row shows a reliable difference."
    two = none + [dict(base, target="pom", metric="nn_jaccard", table="namefam20", mean=0.0029, verdict="B better"),
                  dict(base, target="iso", metric="top5", mean=-0.0123, verdict="A better")]
    t = s2_compare.reliable_sentence(two)
    assert "pom nn_jaccard namefam20 (mean +0.0029, reference better)" in t and "iso top5 struct (mean -0.0123, candidate better)" in t, t
    assert "rank_pct" not in t and "iso top1" not in t and t.endswith(".")
    # the note under the bridge descriptive tables: no margin applied, n_better direction, no "rule" wording
    assert "No equivalence margin is applied" in s2_compare.DESC_NOTE and "n_better counts splits where the candidate is better" in s2_compare.DESC_NOTE
    frames, best, runs, bridges, tables = _report_inputs()
    rows = [dict(base, target=t_, metric=m) for t_, m in s2_compare.DESC_ROWS]
    txt = s2_report.build(frames, best, {**bridges, "q1p5b_bf16_mean": ("EQUIVALENT", rows[:3])}, ladder=["base_A_mean"], runs=runs, tables=tables,
                          exclude_ids={0}, desc={"q1p5b_bf16_mean": rows})
    s3 = _sect(txt, "## 3.")
    assert "Same layers and columns as the table above. No equivalence margin" in s3 and "and rule" not in s3
    assert "No descriptive row shows a reliable difference." in s3
    assert "which is authoritative and also carries the robustness verdict" in _sect(txt, "## 2b.", "## 2c.")
    assert "which is authoritative and also carries the robustness verdict" in _sect(txt, "## 2c.", "## 3.")


def test_bound_formatting_five_decimals_when_tiny():
    import s1f_report, s2_compare
    f = s1f_report._fb
    assert f(-0.00001) == "-0.00001" and f(0.0) == "+0.0000" and f(4.9e-5) == "+0.00005" and f(-0.0011) == "-0.0011" and f(5e-5) == "+0.0001" and f(0.0123) == "+0.0123"
    assert s1f_report._ci(-0.0011, -0.00001) == "[-0.0011, -0.00001]"
    r = dict(target="pom", metric="top1", table="struct", mean=-0.0011, lo=-0.0012, hi=-0.00001, lo_clu=-0.0013, hi_clu=0.2, n_better=1, n_splits=4)
    assert "[-0.0012, -0.00001] | [-0.0013, +0.2000]" in s2_compare._tbl([r])


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            r = f()
            print(r if isinstance(r, str) and r.startswith("SKIP") else f"ok {k}")
    print("ALL STAGE 2 TESTS PASSED")
