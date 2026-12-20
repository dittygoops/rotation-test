"""Stage 1f statistics: paired bootstrap CIs for the conclusion rule.
Two 95% percentile CIs decide a verdict: the hierarchical CI (resample splits, then queries within each drawn split) and the molecule-cluster CI
(molecules, shared across overlapping splits, are the resampling unit; fitted models held fixed). A better / B better only if both exclude 0 on the
same side (rank_pct: lower is better), otherwise no reliable difference. A third CI (mol: splits fixed, queries resampled) is reported alongside.
Per-query metric definitions match s1c_summarize (reimplemented, that script runs on import)."""
import numpy as np
import pandas as pd

METRICS = ("top1", "top5", "rank_pct", "nn_jaccard")


def perq_values(df: pd.DataFrame, metric: str) -> np.ndarray:
    """Per-query metric values for one (config, split) frame. rank_pct uses n_test = len(df)
    (call before any subset selection)."""
    rank = df["rank"].to_numpy(dtype=np.float64)
    if metric == "top1":
        return (rank <= 1).astype(np.float64)
    if metric == "top5":
        return (rank <= 5).astype(np.float64)
    if metric == "rank_pct":
        return (rank - 1) / (len(df) - 1)
    if metric == "nn_jaccard":
        return df["jac_nn"].to_numpy(dtype=np.float64)
    raise ValueError(f"unknown metric {metric}")


def _verdict(lo, hi):
    if lo > 0:
        return "A better"
    if hi < 0:
        return "B better"
    return "no reliable difference"


def _verdict_both(lo, hi, lo_c, hi_c):
    """A better / B better only when the hierarchical and the molecule-cluster CI agree on the side."""
    v, vc = _verdict(lo, hi), _verdict(lo_c, hi_c)
    return v if v == vc else "no reliable difference"


def _cluster_ci(deltas, mids, B, seed):
    """Molecule-cluster bootstrap: the molecule is the sampling unit. Each draw gives every unique mol_id a multinomial
    weight (n_unique draws, equal probability); the estimate is the mean over splits of the weighted mean delta
    (a split with total weight 0 is skipped in that draw)."""
    mols = np.unique(np.concatenate(mids))
    M = len(mols)
    W = np.random.default_rng(seed).multinomial(M, np.full(M, 1.0 / M), size=B).astype(np.float64)   # (B, M)
    num = np.empty((B, len(deltas)))
    den = np.empty((B, len(deltas)))
    for j, (d, ids) in enumerate(zip(deltas, mids)):
        Ws = W[:, np.searchsorted(mols, ids)]
        num[:, j], den[:, j] = Ws @ d, Ws.sum(1)
    est = np.nanmean(num / np.where(den > 0, den, np.nan), axis=1)
    lo, hi = np.percentile(est, [2.5, 97.5])
    return float(lo), float(hi)


def paired_delta(pa: pd.DataFrame, pb: pd.DataFrame, metric: str, splits: list, subset: str | None = None,
                 B: int = 2000, seed: int = 0) -> dict:
    """Mean over splits of the per-split paired delta (A minus B) with a hierarchical and a molecule-cluster bootstrap CI."""
    sign = -1.0 if metric == "rank_pct" else 1.0   # lower rank_pct is better
    deltas, mids = [], []
    for s in splits:
        a = pa[pa["split"] == s].sort_values("mol_id").reset_index(drop=True)
        b = pb[pb["split"] == s].sort_values("mol_id").reset_index(drop=True)
        if a["mol_id"].duplicated().any() or b["mol_id"].duplicated().any():
            raise ValueError(f"duplicate mol_id within split {s}")
        if len(a) != len(b) or not np.array_equal(a["mol_id"].to_numpy(), b["mol_id"].to_numpy()):
            raise ValueError(f"mol_id sets differ between A and B in split {s}")
        va, vb = perq_values(a, metric), perq_values(b, metric)   # n_test from the full frame
        d = va - vb
        if subset is not None:
            d = d[(a["name_type"] == subset).to_numpy()]
        if len(d) == 0:
            raise ValueError(f"subset {subset!r} has zero queries in split {s}")
        deltas.append(d)
        ids = a["mol_id"].to_numpy()
        mids.append(ids if subset is None else ids[(a["name_type"] == subset).to_numpy()])
    S = len(deltas)
    raw_mean = float(np.mean([d.mean() for d in deltas]))
    rng = np.random.default_rng(seed)
    # hierarchical: draw splits with replacement, then resample queries independently within each drawn slot
    pick = rng.integers(0, S, (B, S))
    hier = np.zeros(B)
    for t in range(S):
        slot = np.empty(B)
        for j, d in enumerate(deltas):
            m = pick[:, t] == j
            if m.any():
                slot[m] = d[rng.integers(0, len(d), (int(m.sum()), len(d)))].mean(1)
        hier += slot / S
    # molecules only: splits fixed, queries resampled
    mol = np.mean([d[rng.integers(0, len(d), (B, len(d)))].mean(1) for d in deltas], axis=0)
    lo, hi = np.percentile(hier, [2.5, 97.5])
    lo_m, hi_m = np.percentile(mol, [2.5, 97.5])
    lo_c, hi_c = _cluster_ci(deltas, mids, B, seed)
    lo_s, hi_s = sorted((sign * lo, sign * hi))   # CI of the A-is-better delta
    lo_cs, hi_cs = sorted((sign * lo_c, sign * hi_c))
    return dict(mean=raw_mean, lo=float(lo), hi=float(hi), lo_mol=float(lo_m), hi_mol=float(hi_m),
                lo_clu=lo_c, hi_clu=hi_c,
                n_better=int(sum(sign * d.mean() > 0 for d in deltas)), n_splits=S,
                verdict=_verdict_both(lo_s, hi_s, lo_cs, hi_cs))
