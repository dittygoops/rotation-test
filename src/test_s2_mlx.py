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


if __name__ == "__main__":
    fails = 0
    for t in [test_matches_hf, test_tokenizer_identical]:
        try:
            r = t(); print(r if isinstance(r, str) else "PASS", t.__name__ if not isinstance(r, str) else "")
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAIL", t.__name__); fails += 1
    sys.exit(1 if fails else 0)
