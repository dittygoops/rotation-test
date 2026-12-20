"""Unit test: vectorized AUROC vs sklearn roc_auc_score on random data (with ties and invalid columns)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.metrics import roc_auc_score
from s1b_auroc import auroc_cols, auroc_macro

rng = np.random.default_rng(0)
for trial in range(20):
    n, m = int(rng.integers(30, 300)), 12
    P = rng.standard_normal((n, m))
    if trial % 2:  # heavy ties: round scores to a few levels
        P = np.round(P * 2) / 2
    L = (rng.random((n, m)) < rng.uniform(0.05, 0.5, m)).astype(int)
    L[:, 0] = 0          # no positives -> invalid
    L[:, 1] = 1          # no negatives -> invalid
    auc, valid = auroc_cols(P, L)
    assert not valid[0] and not valid[1] and np.isnan(auc[0]) and np.isnan(auc[1])
    ref = [roc_auc_score(L[:, j], P[:, j]) for j in range(m) if 0 < L[:, j].sum() < n]
    got = auc[valid]
    assert np.allclose(got, ref, atol=1e-12), (trial, got, ref)
    assert abs(auroc_macro(P, L) - np.mean(ref)) < 1e-12
print("AUROC UNIT TEST PASSED (20 random trials incl. ties and invalid columns)")
