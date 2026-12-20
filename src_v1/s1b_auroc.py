"""Vectorized rank-based AUROC for many labels at once (used by stage 1b)."""
import numpy as np
from scipy.stats import rankdata


def auroc_cols(P, L):
    """P (n, m) scores, L (n, m) binary labels. Returns (auc, valid), each of length m.
    AUROC = (sum of positive ranks - npos*(npos+1)/2) / (npos*nneg), with average ranks for ties
    (this is the Mann-Whitney U form, identical to sklearn's roc_auc_score).
    valid = column has at least one positive and one negative; auc is NaN elsewhere."""
    n = P.shape[0]
    R = rankdata(P, axis=0)  # average ranks, all columns in one call
    pos = (L > 0)
    npos = pos.sum(0).astype(np.float64)
    nneg = n - npos
    valid = (npos >= 1) & (nneg >= 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (np.where(pos, R, 0).sum(0) - npos * (npos + 1) / 2) / (npos * nneg)
    return np.where(valid, auc, np.nan), valid


def auroc_macro(P, L, cols=None):
    """Macro AUROC over valid labels (optionally restricted to the boolean mask `cols`)."""
    auc, valid = auroc_cols(P, L)
    if cols is not None:
        auc = np.where(cols, auc, np.nan)
    return float(np.nanmean(auc)) if np.isfinite(auc).any() else float("nan")
