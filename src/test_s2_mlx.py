"""Stage 2 task 4 tests: the MLX extractor reproduces HF hidden_states, and the mlx-community tokenizers equal the HF one.
Run: .venv-mlx/bin/python -I src/test_s2_mlx.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common_s1 import *
from common_s2 import RUNS, PREFIX, SUFFIX, name_span, feat_paths
import s2_extract_mlx as X

HF15 = ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323")
N_MATCH = 30


def named_names():
    m = load_mols().set_index("mol_id")
    ids = variant_ids(load_mols(), "named")
    return ids, [m.loc[i, "prompt_name"] for i in ids]


def cos(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def test_matches_hf():
    from transformers import AutoTokenizer
    path = snap_path(*HF15)
    ref = np.load(f"{FEAT}/base_A_mean.npy", mmap_mode="r")
    ref_ids = np.load(f"{FEAT}/base_A_mean_mol_ids.npy", allow_pickle=False)
    ids, names = named_names()
    assert list(ids) == list(ref_ids), "named molecule order differs from base_A_mean_mol_ids"
    names30 = names[:N_MATCH]
    model = X.load_mlx(path, fp32=True)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    arr, nsel, mx30 = X.extract_names(model, tok, names30)
    assert arr.shape == (N_MATCH, 29, 1536), arr.shape
    for name, n in zip(names30, nsel):
        enc = tok(PREFIX + name + SUFFIX, return_offsets_mapping=True)
        assert len(name_span([tuple(o) for o in enc["offset_mapping"]], len(PREFIX), len(PREFIX) + len(name))) == n
    ref30 = np.asarray(ref[:N_MATCH]).astype(np.float32)
    c = cos(arr, ref30)                       # (30, 29)
    per_layer_min = c.min(0)
    print("per-layer min cosine:", " ".join(f"{x:.8f}" for x in per_layer_min))
    print("overall min", per_layer_min.min(), "mean", c.mean())
    assert per_layer_min.min() >= 0.999, per_layer_min
    # direct fp16 write path: rows equal the cast of the float32 rows, and the running max equals the max of the float32 array
    out16 = np.zeros((5, 29, 1536), np.float16)
    o, nsel5, mx5 = X.extract_names(model, tok, names30[:5], out=out16)
    assert np.array_equal(o, arr[:5].astype(np.float16)) and nsel5 == nsel[:5]
    assert np.allclose(mx5, np.abs(arr[:5]).max(axis=(0, 2)), rtol=0, atol=0)


def test_tokenizer_identical():
    """input_ids AND name-span token indices (from offsets) equal the 1.5B HF tokenizer's for every mlx run whose snapshot exists.
    Returns a SKIP string (printed as SKIP, not ok) when a snapshot is missing."""
    from transformers import AutoTokenizer
    _, names = named_names()
    hf = AutoTokenizer.from_pretrained(snap_path(*HF15), trust_remote_code=False)
    skipped = []
    checked = 0
    for run, r in RUNS.items():
        if r["backend"] != "mlx":
            continue
        try:
            p = snap_path(r["repo"], r["rev"])
        except AssertionError:
            skipped.append(run); continue
        tk = AutoTokenizer.from_pretrained(p, trust_remote_code=False)
        bad = X.tokenizer_mismatches(hf, tk, names)
        print(f"tokenizer {run}: {len(names)} prompts, {len(bad)} differ (ids or name span)")
        assert not bad, (run, bad[:5])
        checked += 1
    assert checked >= 1
    if skipped:
        return f"SKIP (snapshot missing, not checked): {skipped}"


def test_row_status():
    assert X.row_status(np.ones((3, 4), np.float32)) == "ok"
    assert X.row_status(np.full((3, 4), 7e4, np.float32)) == "fp16_overflow"
    nan = np.ones((3, 4), np.float32); nan[1, 2] = np.nan
    inf = np.ones((3, 4), np.float32); inf[2, 0] = np.inf
    assert X.row_status(nan) == "nonfinite_input" and X.row_status(inf) == "nonfinite_input"


def test_disk_ok():
    gib2 = 2 * 1024**3
    assert X.disk_ok(10, 10 + gib2) is False
    assert X.disk_ok(10, 12 + gib2) is True
    assert X.disk_ok(10, 12, reserve_bytes=0) is True and X.disk_ok(10, 10, reserve_bytes=0) is False


def _fake(nan_at=None, big_at=None, period=10**9):
    """Fake model and tokenizer (no weights): one token per character, hidden states are constants, optionally NaN / 7e4 for molecule index j at layer 1."""
    import mlx.core as mx
    from types import SimpleNamespace
    state = {"j": -1}

    def tok(text, return_offsets_mapping=False):
        state["j"] += 1
        return {"input_ids": list(range(len(text))), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def hs(model, ids):
        out = []
        jj = state["j"] % period
        for l in range(3):
            v = 1.0
            if l == 1 and jj == nan_at:
                v = float("nan")
            if l == 1 and jj == big_at:
                v = 7e4
            out.append(mx.full((1, len(ids), 4), v))
        return out
    model = SimpleNamespace(args=SimpleNamespace(num_hidden_layers=2, hidden_size=4))
    return model, tok, hs


def test_extract_nonfinite_raises_runtime_error():
    old = X.hidden_states
    try:
        for out in (np.zeros((3, 3, 4), np.float16), np.zeros((3, 3, 4), np.float32)):
            model, tok, X.hidden_states = _fake(nan_at=1)
            try:
                X.extract_names(model, tok, ["a", "b", "c"], out=out)
                assert False, "expected RuntimeError"
            except RuntimeError as e:
                assert "molecule 1" in str(e) and "layer 1" in str(e), str(e)
                assert not isinstance(e, OverflowError)
    finally:
        X.hidden_states = old


def test_extract_overflow_only_fp16():
    old = X.hidden_states
    try:
        model, tok, X.hidden_states = _fake(big_at=0)
        try:
            X.extract_names(model, tok, ["a", "b"], out=np.zeros((2, 3, 4), np.float16))
            assert False, "expected OverflowError"
        except OverflowError:
            pass
        model, tok, X.hidden_states = _fake(big_at=0)
        arr, _, mxabs = X.extract_names(model, tok, ["a", "b"], out=np.zeros((2, 3, 4), np.float32))
        assert arr[0, 1, 0] == np.float32(7e4) and mxabs[1] == np.float32(7e4)
    finally:
        X.hidden_states = old


def test_fp16_memmap_released_before_float32_alloc():
    import tempfile, weakref
    old_h, old_open = X.hidden_states, np.lib.format.open_memmap
    refs, alive_at_alloc = [], []

    def spy(path, mode="r", dtype=None, shape=None, **k):
        if np.dtype(dtype) == np.float32:
            alive_at_alloc.append(refs[0]() is not None)
            assert not os.path.exists(path), "float16 temp file still present at the float32 allocation"
        m = old_open(path, mode=mode, dtype=dtype, shape=shape, **k)
        if np.dtype(dtype) == np.float16:
            refs.append(weakref.ref(m))
        return m
    np.lib.format.open_memmap = spy
    try:
        model, tok, X.hidden_states = _fake(big_at=1, period=3)
        with tempfile.TemporaryDirectory() as d:
            out, nsel, mx_, stored = X.extract_to_file(model, tok, ["a", "b", "c"], 3, 4, f"{d}/t.tmp.npy", None, "fake")
            assert stored == "float32" and out.dtype == np.float32 and out[:, 1, 0].max() == np.float32(7e4), (stored, out.dtype, out[:, 1, 0])
            assert alive_at_alloc == [False], alive_at_alloc
            del out
        with tempfile.TemporaryDirectory() as d:        # a non-finite row leaves no temp file behind
            model, tok, X.hidden_states = _fake(nan_at=1)
            try:
                X.extract_to_file(model, tok, ["a", "b", "c"], 3, 4, f"{d}/t.tmp.npy", None, "fake")
                assert False
            except RuntimeError:
                pass
            assert not os.path.exists(f"{d}/t.tmp.npy")
    finally:
        np.lib.format.open_memmap, X.hidden_states = old_open, old_h


def test_prealloc_allocates_blocks_and_keeps_data():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = f"{d}/a.npy"
        mm = np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(40, 3, 4096))      # about 1 MB
        size = 40 * 3 * 4096 * 2
        sparse = os.stat(f).st_blocks * 512
        X.prealloc(mm, block_bytes=100_000)
        assert os.stat(f).st_blocks * 512 >= size, (sparse, os.stat(f).st_blocks * 512, size)
        assert not mm.any()
        mm[:] = 3.0; mm.flush(); del mm
        assert (np.load(f) == 3.0).all()


def test_extraction_bit_identical_with_prealloc_and_stale_tmp_removed():
    import tempfile
    old_h, old_du = X.hidden_states, X.shutil.disk_usage
    seen = []
    try:
        model, tok, X.hidden_states = _fake()
        ref = X.extract_names(model, tok, ["a", "bb", "ccc"], out=np.zeros((3, 3, 4), np.float16))[0]
        model, tok, X.hidden_states = _fake()
        with tempfile.TemporaryDirectory() as d:
            tmp = f"{d}/t.tmp.npy"
            open(tmp, "wb").write(b"stale" * 1000)

            def du(p):
                seen.append(os.path.exists(tmp))
                return old_du(p)
            X.shutil.disk_usage = du
            out, nsel, mx_, stored = X.extract_to_file(model, tok, ["a", "bb", "ccc"], 3, 4, tmp, None, "fake")
            assert seen == [False], seen              # the stale temp file was gone before free space was measured
            assert stored == "float16" and np.array_equal(np.asarray(out), ref)
            del out
    finally:
        X.hidden_states, X.shutil.disk_usage = old_h, old_du


def test_post_failure_removes_tmp():
    import tempfile
    old = X.hidden_states
    try:
        for exc in (AssertionError("boom"), KeyboardInterrupt()):
            model, tok, X.hidden_states = _fake()
            with tempfile.TemporaryDirectory() as d:
                def post(arr):
                    raise exc
                try:
                    X.extract_to_file(model, tok, ["a", "b"], 3, 4, f"{d}/t.tmp.npy", None, "fake", post=post)
                    assert False
                except type(exc):
                    pass
                assert not os.path.exists(f"{d}/t.tmp.npy")
    finally:
        X.hidden_states = old


def test_preflight_checks_before_load():
    import tempfile, json as _j
    old_du = X.shutil.disk_usage
    class Lg:
        def __init__(self): self.w = []
        def warning(self, m): self.w.append(m)
    try:
        with tempfile.TemporaryDirectory() as d:
            _j.dump({"num_hidden_layers": 27, "hidden_size": 3584}, open(f"{d}/config.json", "w"))
            tmp = f"{d}/x.npy.tmp.npy"
            open(tmp, "wb").write(b"stale")
            n = 4963
            need16, need32 = n * 28 * 3584 * 2, n * 28 * 3584 * 4
            gib2 = 2 * 1024**3
            X.shutil.disk_usage = lambda p: type("U", (), {"free": int(1.1 * need16 + gib2 - 1)})()
            try:
                X.preflight("r", d, n, tmp); assert False
            except SystemExit as e:
                assert "float16" in str(e) and "nothing was loaded" in str(e)
            assert not os.path.exists(tmp)
            lg = Lg()
            X.shutil.disk_usage = lambda p: type("U", (), {"free": int(1.1 * need16 + gib2 + 1)})()
            X.preflight("r", d, n, tmp, lg)
            assert len(lg.w) == 1 and "float32 retry" in lg.w[0]
            lg = Lg()
            X.shutil.disk_usage = lambda p: type("U", (), {"free": int(1.1 * need32 + gib2 + 1)})()
            X.preflight("r", d, n, tmp, lg)
            assert lg.w == []
    finally:
        X.shutil.disk_usage = old_du


if __name__ == "__main__":
    fails = 0
    for t in [test_prealloc_allocates_blocks_and_keeps_data, test_extraction_bit_identical_with_prealloc_and_stale_tmp_removed, test_post_failure_removes_tmp, test_preflight_checks_before_load, test_fp16_memmap_released_before_float32_alloc, test_row_status, test_disk_ok, test_extract_nonfinite_raises_runtime_error, test_extract_overflow_only_fp16, test_matches_hf, test_tokenizer_identical]:
        try:
            r = t(); print(r if isinstance(r, str) else "PASS", t.__name__ if not isinstance(r, str) else "")
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAIL", t.__name__); fails += 1
    sys.exit(1 if fails else 0)
