"""Stage 1f: sensitivity of the letters baselines to the SVD solver. letters_name and letters_iupac use TruncatedSVD(512, random_state=0)
(randomized, deterministic given the seed). This script recomputes the wproc k=256 numbers on struct_s0..s4 with that solver and with
algorithm="arpack" (exact), using the stage 1b pipeline functions, and writes results/v2/s1f_letters_svd_check.md.
A sanity line checks that the randomized numbers reproduce the letters_name rows of results/v2/s1b_results.csv."""
import os, sys, functools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv = sys.argv; sys.argv = sys.argv[:1]
import s1b_eval as s1b
sys.argv = _argv
from common_s1 import *
from s1_procrustes import procrustes_fit
from sklearn.decomposition import TruncatedSVD

s1e = s1b.s1e
SPL = [f"struct_s{i}" for i in range(5)]; MET = ["top1", "top5", "rank_pct", "nn_jaccard"]; K = 256
RANDOMIZED = s1e.TruncatedSVD

def compute(fs, split, tg):
    S, tr = s1b.pca_scores(fs, None, split); te = ~tr; ids = fs.ids
    ntype = s1b.mols.loc[ids, "name_type"].values[te]
    J, chance, oracle = s1b.jaccard_info(ids, split, te)
    Y = s1b.T[tg][ids].astype(np.float64); ymu = Y[tr].mean(0); Ytr = Y[tr] - ymu; Yte = Y[te] - ymu
    k = min(K, S.shape[1]); Xa, Xb = s1b.whiten(S[tr][:, :k], S[te][:, :k])
    R, s = procrustes_fit(Xa, Ytr)
    m = s1b.retrieval_metrics(s * Xb @ R, Yte, ntype, J, chance, oracle)
    return {x: m[x] for x in MET}

def main():
    FS = s1b.build_fs(); res = {}
    for solver in ("randomized", "arpack"):
        s1e.TruncatedSVD = RANDOMIZED if solver == "randomized" else functools.partial(RANDOMIZED, algorithm="arpack")
        for name in ("letters_name", "letters_iupac"):
            for sp in SPL:
                for tg in ("pom", "iso"):
                    res[(solver, name, sp, tg)] = compute(FS[name], sp, tg)
    s1e.TruncatedSVD = RANDOMIZED
    csv = pd.read_csv(f"{RES}/s1b_results.csv")
    csv = csv[(csv.feature_set == "letters_name") & (csv.method == "wproc") & (csv.k == K) & (csv.control == "none")]
    rep = 0.0
    for sp in SPL:
        for tg in ("pom", "iso"):
            for m in MET:
                v = csv[(csv.split == sp) & (csv.target == tg) & (csv.metric == m)]["value"]
                assert len(v) == 1, (sp, tg, m, len(v))
                rep = max(rep, abs(float(v.iloc[0]) - res[("randomized", "letters_name", sp, tg)][m]))
    L = ["# Letters baselines: randomized vs arpack SVD (stage 1f)\n",
         "wproc k=256, struct_s0..s4. `rand` = `TruncatedSVD(512, random_state=0)` (the pipeline setting), `arpack` = `TruncatedSVD(512, random_state=0, algorithm=\"arpack\")`.\n",
         f"Sanity: max abs difference between the randomized numbers recomputed here and the letters_name rows of `results/v2/s1b_results.csv`: {rep:.3e}.\n",
         "| feature set | target | split | " + " | ".join(f"{m} rand | {m} arpack | {m} diff" for m in MET) + " |",
         "|---|---|---|" + "---|---|---|" * len(MET)]
    mx = 0.0; per = {}
    for name in ("letters_name", "letters_iupac"):
        for tg in ("pom", "iso"):
            for sp in SPL:
                a, b = res[("randomized", name, sp, tg)], res[("arpack", name, sp, tg)]
                cs = []
                for m in MET:
                    d = b[m] - a[m]; mx = max(mx, abs(d)); per[m] = max(per.get(m, 0.0), abs(d))
                    cs.append(f"{a[m]:.4f} | {b[m]:.4f} | {d:+.4f}")
                L.append(f"| {name} | {tg} | {sp} | " + " | ".join(cs) + " |")
    L.append(f"\nMax abs diff over all rows and metrics: {mx:.4f}. Per metric: " + ", ".join(f"{m} {per[m]:.4f}" for m in MET) + ".\n")
    out = guard_write(f"{RES}/s1f_letters_svd_check.md"); open(out, "w").write("\n".join(L)); print("\n".join(L)); print("wrote", out)
    assert rep < 1e-9, f"randomized numbers do not reproduce s1b_results.csv: {rep}"

if __name__ == "__main__":
    main()
