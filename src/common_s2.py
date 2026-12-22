"""Stage 2 shared helpers: model registry and torch-free utilities. Imports only numpy/pandas (via common_s1), no torch or transformers."""
import os
import numpy as np
from common_s1 import FEAT

_Q15 = ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323")
_Q05 = ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987")
_Q3 = ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b")


def _r(repo_rev, backend, dtype, init, size, ref=None, rand=None):
    return dict(repo=repo_rev[0], rev=repo_rev[1], backend=backend, dtype=dtype, init=init, size=size, ref=ref, rand=rand)


RUNS = {
    "base_A_mean": _r(_Q15, "hf", "fp32", "pretrained", "1.5B", rand="rand_A_mean"),
    "rand_A_mean": _r(_Q15, "hf", "fp32", "random", "1.5B"),
    "q1p5b_bf16_mean": _r(_Q15, "hf", "bf16", "pretrained", "1.5B", ref="base_A_mean"),
    "q0p5b_mean": _r(_Q05, "hf", "fp32", "pretrained", "0.5B", rand="q0p5b_rand_mean"),
    "q0p5b_rand_mean": _r(_Q05, "hf", "fp32", "random", "0.5B"),
    "q3b_bf16_mean": _r(_Q3, "hf", "bf16", "pretrained", "3B", rand="q3b_rand_bf16_mean"),
    "q3b_rand_bf16_mean": _r(_Q3, "hf", "bf16", "random", "3B"),
    "q1p5b_4bit_mean": _r(("mlx-community/Qwen2.5-1.5B-4bit", "df5d0cfe2b3cab6481bc34dd4474be883bfec031"), "mlx", "4bit", "pretrained", "1.5B", ref="base_A_mean"),
    "q3b_4bit_mean": _r(("mlx-community/Qwen2.5-3B-4bit", "76ae31041917ee0ef78284988aca339694acb7e9"), "mlx", "4bit", "pretrained", "3B", ref="q3b_bf16_mean"),
    "q7b_4bit_mean": _r(("mlx-community/Qwen2.5-7B-4bit", "fd815ff0a73b38d0fb29c00a57cca80fe778462c"), "mlx", "4bit", "pretrained", "7B"),
    "q14b_4bit_mean": _r(("mlx-community/Qwen2.5-14B-4bit", "0f1738aed0547c024ae7bde3e017c041a255789f"), "mlx", "4bit", "pretrained", "14B"),
}

PREFIX, SUFFIX = "The smell of ", " is"


def to_fp16_checked(a):
    """Cast to float16. Returns (fp16 array, max|value| per layer over axis 1). Raises OverflowError on inf/NaN after the cast.
    Peak extra memory is the fp16 copy plus one layer slice (no full float32 copies)."""
    a = np.asarray(a)
    with np.errstate(over="ignore", invalid="ignore"):
        h = a.astype(np.float16)
    if not np.isfinite(h).all():      # NaN survives the cast, so this also catches NaN in the input
        raise OverflowError("fp16 cast produced inf or NaN")
    mx = [float(np.abs(a[:, l]).max()) for l in range(a.shape[1])] if a.ndim == 3 else \
        [float(x) for x in np.abs(a.astype(np.float32)).max(axis=tuple(i for i in range(a.ndim) if i != 1))]
    return h, mx


def name_span(offsets, a, b):
    """Token indices whose character range overlaps the name range [a, b). Empty (special) tokens are skipped."""
    return [i for i, (s, e) in enumerate(offsets) if e > s and s < b and e > a]


def feat_paths(run):
    """(features npy, mol_ids npy, meta json) paths of a run. $S2_FEAT overrides the directory (scratch re-extraction checks); default data/features_v2."""
    d = os.environ.get("S2_FEAT") or FEAT
    return f"{d}/{run}.npy", f"{d}/{run}_mol_ids.npy", f"{d}/{run}_meta.json"
