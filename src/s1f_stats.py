"""Stage 1f statistics: hierarchical paired bootstrap for the conclusion rule.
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


def paired_delta(pa: pd.DataFrame, pb: pd.DataFrame, metric: str, splits: list, subset: str | None = None,
                 B: int = 2000, seed: int = 0) -> dict:
    """Mean over splits of the per-split paired delta (A minus B) with a hierarchical bootstrap CI."""
    sign = -1.0 if metric == "rank_pct" else 1.0   # lower rank_pct is better
    deltas = []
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
    lo_s, hi_s = sorted((sign * lo, sign * hi))   # CI of the A-is-better delta
    return dict(mean=raw_mean, lo=float(lo), hi=float(hi), lo_mol=float(lo_m), hi_mol=float(hi_m),
                n_better=int(sum(sign * d.mean() > 0 for d in deltas)), n_splits=S,
                verdict=_verdict(lo_s, hi_s))
