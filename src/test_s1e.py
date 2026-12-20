"""Stage 1e unit tests: fp32 dtype assert, name-cleaning cases, sub_fs composition, chem_fp train-median imputation.
Run: .venv-llm/bin/python -I src/test_s1e.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["RT_VERSION"] = "v2"
from common_s1 import *

# ---- 1. fp32 assert ----
import torch
from transformers import Qwen2Config, AutoModelForCausalLM
cfg = Qwen2Config(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=100)
m32 = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
assert assert_fp32(m32)
m16 = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
try:
    assert_fp32(m16); raise SystemExit("FAIL: bf16 model passed the fp32 assert")
except AssertionError:
    pass
assert assert_fp32(m16.float())
print("fp32 assert OK (fp32 passes, bf16 rejected, .float() fixes)")

# ---- 2. name cleaning ----
CASES = {
    # stereo / isomer qualifiers are stripped
    "2-hexenal, (e)-": "2-hexenal", "carvone, (+-)-": "carvone", "cadinene, (-)-": "cadinene", "x, (z)-": "x",
    "ethyl 2,4-decadienoate, (2e,4z)-": "ethyl 2,4-decadienoate", "foo, (1r,3as,4ar,6ar,7as,7br)-": "foo",
    "foo, (3aalpha,4alpha,7alpha,7aalpha)-": "foo", "foo, (3r-trans)-": "foo", "foo, (alphaz)-": "foo", "foo, (+/-)-": "foo",
    "foo, (dl)-": "foo", "foo, (rs)-": "foo", "foo, (cis)-": "foo", "foo, (±)-": "foo", "foo, (2e)-, (+-)-": "foo",
    "calamenene (mixed isomers)": "calamenene", "foo, (mixed isomers)": "foo", "foo, mixed isomers": "foo", "foo (isomers)": "foo",
    "vanillin cas 121-33-5": "vanillin", "vanillin (cas no. 121-33-5)": "vanillin", "vanillin, 121-33-5": "vanillin",
    # real substituents are kept (the v1 bug)
    "benzene, (1-ethoxyethoxy)-": "benzene, (1-ethoxyethoxy)-", "pyrazine, (2-methylpropyl)-": "pyrazine, (2-methylpropyl)-",
    "quinoline, (1,1-dimethylethyl)-": "quinoline, (1,1-dimethylethyl)-", "acetaldehyde, (octyloxy)-": "acetaldehyde, (octyloxy)-",
    "cyclohexanol, (4-ethylbicyclo[2.2.1]hept-2-yl)-": "cyclohexanol, (4-ethylbicyclo[2.2.1]hept-2-yl)-",
    "foo, (red)-": "foo, (red)-", "foo, (sel)-": "foo, (sel)-",
    "cyclohexanol, (2,2,3-trimethylnorbornanyl)-(mixed isomers)": "cyclohexanol, (2,2,3-trimethylnorbornanyl)-",
    "(+-)-cashmeran": "(+-)-cashmeran", "vanillin": "vanillin",
}
for raw, want in CASES.items():
    got = clean_prompt_name(raw)
    assert got == want, (raw, got, want)
assert clean_prompt_name_v1("benzene, (1-ethoxyethoxy)-") == "benzene"   # documents the v1 behaviour that was fixed
assert clean_prompt_name(None) is None and clean_prompt_name(float("nan")) is None and clean_prompt_name("") is None
print(f"name cleaning OK ({len(CASES)} cases)")

# ---- 3. sub_fs composes ----
_argv = sys.argv; sys.argv = sys.argv[:1]
import s1_eval as s1e
sys.argv = _argv
n = 40
ids = np.arange(100, 100 + n)
arr = np.arange(n * 3 * 4, dtype=np.float32).reshape(n, 3, 4)          # (n, layers, dim), row i identifies itself
fs = s1e.FS("x", "x", "llm", ids, arr=arr)
tr = np.ones(n, bool)
a = s1e.sub_fs(fs, ids[[5, 7, 9, 11, 20, 30]], "a")                   # first subset
b = s1e.sub_fs(a, ids[[9, 20, 7]], "b")                               # subset of a subset: must compose
assert np.array_equal(s1e.raw_X(b, 1, np.ones(3, bool)), arr[[9, 20, 7], 1, :]), "sub_fs of a subset picked the wrong rows"
c = s1e.sub_fs(fs, ids[[9, 20, 7]], "c")
assert np.array_equal(s1e.raw_X(c, 2, np.ones(3, bool)), s1e.raw_X(b, 2, np.ones(3, bool)))
# non-LLM kinds and letters
d = s1e.FS("d", "d", "dense", ids, arr=arr[:, 0, :]); d2 = s1e.sub_fs(s1e.sub_fs(d, ids[[1, 2, 3, 4]], "d1"), ids[[4, 2]], "d2")
assert np.array_equal(d2.arr, arr[[4, 2], 0, :])
l = s1e.FS("l", "l", "letters", ids, strings=[f"s{i}" for i in range(n)])
l2 = s1e.sub_fs(s1e.sub_fs(l, ids[[3, 4, 5]], "l1"), ids[[5, 3]], "l2")
assert l2.strings == ["s5", "s3"] and list(l2.ids) == [ids[5], ids[3]]
print("sub_fs OK (composes for llm, dense, letters)")

# ---- 4. chem_fp: train-median imputation, not all-molecule median ----
rng = np.random.default_rng(0)
N = 60
A = np.concatenate([rng.integers(0, 2, (N, 2048)).astype(np.float32), rng.normal(size=(N, 5)).astype(np.float32)], 1)
trm = np.arange(N) < 40
A[45, 2048] = np.nan; A[3, 2049] = np.nan; A[50, 2050] = np.inf
A[:40, 2048] = np.where(np.arange(40) < 20, 1.0, 3.0)      # train median of col 0 = 2.0
A[40:, 2048] = 100.0                                         # test rows far away: the all-molecule median would be different
A[45, 2048] = np.nan
X = s1e.chem_transform(A, trm)
Dtr = A[:40, 2048:].astype(np.float64)
mu0 = np.nanmean(np.where(np.isnan(Dtr), np.nan, Dtr)[:, 0])
# imputed test cell = train median 2.0 (before z-scoring)
D = A[:, 2048:].astype(np.float64); D[~np.isfinite(D)] = np.nan
med = np.nanmedian(D[trm], 0); assert med[0] == 2.0
Dimp = D.copy(); r, c_ = np.where(np.isnan(Dimp)); Dimp[r, c_] = med[c_]
mu, sd = Dimp[trm].mean(0), Dimp[trm].std(0)
want = np.clip((2.0 - mu[0]) / sd[0], -10, 10)
assert abs(X[45, 2048] - want) < 1e-4, (X[45, 2048], want)
all_med = np.nanmedian(D[:, 0]); assert all_med != 2.0
assert np.isfinite(X).all() and np.abs(X[:, 2048:]).max() <= 10
assert np.array_equal(X[:, :2048], A[:, :2048])              # bits untouched
print("chem_fp train-median imputation OK")
print("ALL STAGE 1E UNIT TESTS PASSED")
