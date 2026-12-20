"""Stage 1d: tables from results/s1d_perquery.parquet -> results/s1d_summary.md, plus results/figs/fig_namefam.{png,svg}.
Mean ± sd over namefam_s0..s4, struct-split mean (s1c per-query table) alongside. Paired deltas: per-split bootstrap 95% CI over
test molecules (1,000 resamples, seed 0, same resampling scheme as s1c). s1c_summarize is not imported (it writes files on import)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

NFS = [f"namefam_s{i}" for i in range(5)]; STR = [f"struct_s{i}" for i in range(5)]
d1 = pd.read_parquet(f"{RES}/s1d_perquery.parquet"); d0 = pd.read_parquet(f"{RES}/s1c_perquery.parquet")
REP = json.load(open(f"{RES}/s1d_splits_report.json"))
HEAD = ["rand_A", "rand_A_mean", "base_A", "base_A_mean", "inst_A", "inst_A_mean", "letters_name", "letters_iupac", "minilm_name",
        "base_IUPAC", "chem_fp", "base_ID"]
MET = ["top1", "top5", "rank_pct", "median_rank", "nn_jaccard", "miss_overlap"]
_c = {}
def getq(df, tag, fs, tg, sp, method="wproc", k=256):
    key = (tag, fs, tg, sp, method, k)
    if key not in _c:
        x = df[(df.feature_set == fs) & (df.target == tg) & (df.split == sp) & (df.method == method) & (df.k == k)]
        _c[key] = x.sort_values("mol_id").reset_index(drop=True)
    return _c[key]
def mv(x, n=None):
    if len(x) == 0: return {m: np.nan for m in MET} | {"top5": np.nan, "n": 0}
    r = x["rank"].values; j = x["jac_nn"].values.astype(np.float64); miss = r > 1
    return {"top1": float((r <= 1).mean()), "top5": float((r <= 5).mean()), "rank_pct": float(((r - 1) / (n - 1)).mean()),
            "median_rank": float(np.median(r)), "nn_jaccard": float(j.mean()),
            "miss_overlap": float(j[miss].mean()) if miss.any() else np.nan, "n": len(x)}
def metr(df, tag, fs, tg, sp, sel=None, method="wproc", k=256):
    x = getq(df, tag, fs, tg, sp, method, k); n = len(x)
    return mv(x if sel is None else x[sel(x)], n)
ms = ms5   # primary = mean ± sd over namefam_s1..s4, [5-split mean] alongside
def cell(vals_nf, vals_st, d=3):
    return f"{ms(vals_nf, d)} (struct s1..s4: {np.nanmean(np.asarray(vals_st, float)[1:]):.{d}f})"

DM = ["top1", "top5", "rank_pct", "nn_jaccard"]
def stat(m, r, j, n, idx=None):
    v = {"top1": (r <= 1).astype(float), "top5": (r <= 5).astype(float), "rank_pct": (r - 1) / (n - 1), "nn_jaccard": j.astype(np.float64)}[m]
    return v.mean() if idx is None else v[idx].mean(1)
def paired(A, B, sel=None, nfull=None, n_boot=1000, seed=0):
    assert np.array_equal(A.mol_id.values, B.mol_id.values)
    n_full = len(A)
    if sel is not None:
        s = sel(A).values; A, B = A[s], B[s]
    n = len(A); idx = np.random.default_rng(seed).integers(0, n, (n_boot, n)); out = {}
    for m in DM:
        a = (A["rank"].values, A["jac_nn"].values); b = (B["rank"].values, B["jac_nn"].values)
        dd = stat(m, *a, n_full, idx) - stat(m, *b, n_full, idx)
        out[m] = (stat(m, *a, n_full) - stat(m, *b, n_full), *np.percentile(dd, [2.5, 97.5]))
    return out
def point_delta(df, tag, A, B, tg, sp, sel=None, kA=256, kB=256, mA="wproc", mB="wproc"):
    a = metr(df, tag, A, tg, sp, sel, mA, kA); b = metr(df, tag, B, tg, sp, sel, mB, kB)
    return {m: a[m] - b[m] for m in DM}
def dtable(P, rows, labcols):
    P("| " + " | ".join(labcols) + " | mean ± sd [5-split] | splits better (s1..s4, all 5) | " + " | ".join(f"s{i}" for i in range(5)) + " | struct s1..s4 mean |")
    P("|" + "---|" * (len(labcols) + 2 + 5 + 1))
    for lab, per, st, metric in rows:
        d = np.array([x[0] for x in per])
        better = cnt5(d, (lambda x: x < 0) if metric == "rank_pct" else (lambda x: x > 0))
        P("| " + " | ".join(lab) + f" | {ms(d)} | {better} | " + " | ".join(f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]" for x in per) + f" | {np.nanmean(np.asarray(st, float)[1:]):+.3f} |")

out = []; P = out.append
common = lambda x: x["name_type"] == "common"; systematic = lambda x: x["name_type"] == "systematic"
SUBS = [("all", None), ("common", common), ("systematic", systematic)]
P("# Stage 1d summary: name-family + structure twin-free splits\n")
P("Built from `results/s1d_perquery.parquet`. **Primary numbers: mean ± sd over namefam_s1..s4** (namefam_s0 is the split whose struct twin selected the layers), with the 5-split mean (s0..s4) in brackets, and `(struct s1..s4: x)` the mean over struct_s1..s4 from `results/s1c_perquery.parquet` "
  "for the same feature set and config (struct test sets are all molecules of that split, so for chem_fp, base_ID etc. they differ slightly from the named-only namefam sets). "
  "wproc k=256 at the published struct_s0-best layers (`results/s1b_best_layers.json`, not re-picked). Ranking is among all test molecules of the split. "
  "`rank_pct` = mean of (rank-1)/(n_test-1): **lower is better** (0 = always rank 1, ~0.5 = chance). `median_rank` = median half-rank (lower is better). "
  "`miss_overlap` = mean nn Jaccard over queries with rank > 1. Paired deltas are A minus B with a per-split bootstrap 95% CI (1,000 resamples, seed 0); "
  "`splits better` counts splits where A beats B (delta > 0, except rank_pct where delta < 0 is better), as `k/4 (k5/5)` over s1..s4 and over all five.\n")

# ---- split construction
P("## 0. Split construction\n")
P(f"Graph over the 4,963 named molecules. Edge: Tanimoto >= 0.7 (Morgan r2, 2048) or name cosine >= tau in the letters-only TF-IDF space (char_wb 1-4, min_df 2, sublinear tf, fit on all names, L2-normalised, before SVD). Components kept whole; test ~20%.\n")
P("### 0a. tau table\n")
P("| tau | components | largest component | largest % | % of molecules in singleton components |\n|---|---|---|---|---|")
for t in ("0.4", "0.5", "0.6", "0.7"):
    r = REP["taus"][t]; P(f"| {t} | {r['n_components']} | {r['largest']} | {r['largest_pct']:.1f}% | {r['singleton_pct']:.1f}% |")
_ok = [t for t in ("0.4", "0.5", "0.6", "0.7") if REP["taus"][t]["largest"] <= 0.10 * 4963]
_rc = REP["taus"][str(REP["chosen_tau"])]
P(f"\nRule (fixed in advance): lowest tau whose largest component is <= 10% of molecules (<= 496); " +
  (f"qualifying taus: {_ok}, so tau = {REP['chosen_tau']}. " if _ok else "none qualifies, so tau = 0.7 by the fallback. ") + f"**Chosen tau = {REP['chosen_tau']}.** "
  f"At the chosen tau the largest component holds {_rc['largest']:,} molecules ({_rc['largest_pct']:.1f}%)" +
  ("; it is always in train (it exceeds the 22% cap), so the test sets are drawn only from the smaller families.\n" if _rc['largest'] > 0.22 * 4963 else ".\n"))
P("### 0b. Example multi-member name families (5 per tau, up to 6 names each, random, seed 0)\n")
for t in ("0.4", "0.5", "0.6", "0.7"):
    P(f"**tau = {t}**\n")
    for e in REP["taus"][t]["examples"]: P(f"- (family size {e['size']}) " + "; ".join(e["names"]))
    P("")
P("### 0c. Verification per seed\n")
P("Name cosine here is in the all-names TF-IDF space used to build the graph. `struct median` is the same median max name cosine to train for the struct split of the same seed (named test molecules only).\n")
P("| split | n_test | n_train | frac test Tanimoto >= 0.7 to train | frac test name cos >= tau to train | max Tanimoto | max name cos | median max name cos | struct median max name cos | frac common test | frac common train |\n|---|---|---|---|---|---|---|---|---|---|---|")
for s in NFS:
    r = REP["seeds"][s]
    P(f"| {s} | {r['n_test']} | {r['n_train']} | {r['frac_test_tanimoto_ge_0p7']:.3f} | {r['frac_test_namecos_ge_tau']:.3f} | {r['max_tanimoto_test_to_train']:.3f} | {r['max_namecos_test_to_train']:.3f} | {r['median_max_namecos']:.3f} | {r['median_max_namecos_struct_same_seed']:.3f} | {r['frac_common_test']:.3f} | {r['frac_common_train']:.3f} |")
P("")
# max_letters_cos (train-fit vectoriser) as a second check
q = d1[(d1.feature_set == "letters_name") & (d1.target == "pom") & (d1.method == "wproc")]
q0 = d0[(d0.feature_set == "letters_name") & (d0.target == "pom") & (d0.method == "wproc") & (d0.k == 256)]
P("Median `max_letters_cos` (train-fit letters_name vectoriser, the s1c definition), namefam vs struct: " +
  ", ".join(f"s{i}: {q[q.split==f'namefam_s{i}'].max_letters_cos.median():.3f} vs {q0[q0.split==f'struct_s{i}'].max_letters_cos.median():.3f}" for i in range(5)) + ".\n")

# ---- 1 headline
P("## 1. Headline (wproc k=256)\n")
for tg in ("pom", "iso"):
    P(f"### 1{'a' if tg=='pom' else 'b'}. {tg} target\n")
    P("| row | layer | top1 | top5 | rank_pct (lower better) | median rank | nn_jaccard | miss_overlap | n_test |\n|---|---|---|---|---|---|---|---|---|")
    rows = [(f, "wproc") for f in HEAD] + [("letters_name", "wproc_shuffled"), ("base_A_mean", "wproc_shuffled")]
    for f, meth in rows:
        M = [metr(d1, "d1", f, tg, s, None, meth) for s in NFS]
        if meth == "wproc": Ms = [metr(d0, "d0", f, tg, s) for s in STR]
        else: Ms = None
        lay = BEST_L = json.load(open(f"{RES}/s1b_best_layers.json")).get(f, {}).get(f"wproc_{tg}", "-")
        cells = []
        for m in MET:
            cells.append(cell([x[m] for x in M], [x[m] for x in Ms], 1 if m == "median_rank" else 3) if Ms else ms([x[m] for x in M], 1 if m == "median_rank" else 3))
        P(f"| {f}{' (shuffled control)' if meth!='wproc' else ''} | {lay} | " + " | ".join(cells) + f" | {np.mean([x['n'] for x in M]):.0f} |")
    P("")

# ---- 2 name type
for tg in ("pom", "iso"):
    P(f"## 2{'a' if tg=='pom' else 'b'}. Name type, {tg} target (wproc k=256; ranking among all test molecules)\n")
    for lab, sel in SUBS[1:]:
        P(f"### {tg}: {lab} test names\n")
        P("| row | top1 | top5 | rank_pct (lower better) | median rank | nn_jaccard | miss_overlap | n (mean) |\n|---|---|---|---|---|---|---|---|")
        for f in HEAD:
            M = [metr(d1, "d1", f, tg, s, sel) for s in NFS]; Ms = [metr(d0, "d0", f, tg, s, sel) for s in STR]
            P(f"| {f} | " + " | ".join(cell([x[m] for x in M], [x[m] for x in Ms], 1 if m == "median_rank" else 3) for m in MET) + f" | {np.mean([x['n'] for x in M]):.0f} |")
        P("")
P("## 2c. Paired deltas against letters_name (wproc k=256)\n")
P("Delta = A minus letters_name. rank_pct: negative favours A.\n")
for tg in ("pom", "iso"):
    for A in ("base_A_mean", "inst_A_mean"):
        P(f"### {tg}: {A} minus letters_name\n")
        rows = []
        for lab, sel in SUBS:
            per = {s: paired(getq(d1, "d1", A, tg, s), getq(d1, "d1", "letters_name", tg, s), sel) for s in NFS}
            st = {s: point_delta(d0, "d0", A, "letters_name", tg, s, sel) for s in STR}
            for m in DM: rows.append(((lab, m), [per[s][m] for s in NFS], [st[s][m] for s in STR], m))
        dtable(P, rows, ("subset", "metric")); P("")

# ---- 3 added value
P("## 3. Added value (ridge_concat)\n")
P("Combination minus base alone on the same molecules and split (`@named` = base alone on the named molecules). Struct column: same contrast from s1c (point deltas, mean over struct splits). Top1/top5/nn_jaccard/rank_pct as above; rank_pct negative is better.\n")
PAIRS = [("letters_name+base_A_mean", "letters_name@named", "letters + trained Qwen vs letters"),
         ("letters_name+rand_A_mean", "letters_name@named", "letters + random Qwen vs letters"),
         ("chem_fp+base_A_mean", "chem_fp@named", "chem_fp + trained Qwen vs chem_fp"),
         ("letters_name+base_A_mean", "letters_name+rand_A_mean", "trained minus random (letters + base_A_mean vs letters + rand_A_mean)")]
def rk(fs, df): return 256 if "@" in fs else 512
for tg in ("pom", "iso"):
    P(f"### 3a. Absolute scores, {tg} (ridge_concat)\n")
    P("| feature set | top1 | top5 | rank_pct | nn_jaccard | n_test |\n|---|---|---|---|---|---|")
    for f in ["letters_name@named", "letters_name+base_A_mean", "letters_name+rand_A_mean", "chem_fp@named", "chem_fp+base_A_mean"]:
        M = [metr(d1, "d1", f, tg, s, None, "ridge_concat", rk(f, d1)) for s in NFS]
        P(f"| {f} | " + " | ".join(ms([x[m] for x in M]) for m in ("top1", "top5", "rank_pct", "nn_jaccard")) + f" | {np.mean([x['n'] for x in M]):.0f} |")
    P("")
    P(f"### 3b. {tg}: paired deltas\n")
    rows = []
    for A, B, lab in PAIRS:
        per = {s: paired(getq(d1, "d1", A, tg, s, "ridge_concat", rk(A, d1)), getq(d1, "d1", B, tg, s, "ridge_concat", rk(B, d1))) for s in NFS}
        st = {s: point_delta(d0, "d0", A, B, tg, s, None, rk(A, d0), rk(B, d0), "ridge_concat", "ridge_concat") for s in STR}
        for m in DM: rows.append(((lab, m), [per[s][m] for s in NFS], [st[s][m] for s in STR], m))
    dtable(P, rows, ("contrast", "metric")); P("")

P("## 4. Notes\n")
_nn = {f: int(d1[(d1.feature_set == f) & (d1.target == "pom") & (d1.method == "wproc") & (d1.split == "namefam_s0")].shape[0]) for f in HEAD}
P("- Test molecules per feature set in namefam_s0 (named molecules only; feature sets missing a few molecules have slightly smaller test sets): " + ", ".join(f"{f} {n}" for f, n in _nn.items()) + ".")
P("- The shuffled controls (letters_name, base_A_mean) permute the train rows of the target (seed 0), as in s1b; they are stored with method `wproc_shuffled`.")
open(f"{RES}/s1d_summary.md", "w").write("\n".join(out)); print("wrote s1d_summary.md")

# ---------------- figure ----------------
DARK = "#191919"
COL = {"rand_A_mean": "#9c9c9c", "letters_name": "#f47230", "base_A_mean": "#0b3d8c", "chem_fp": "#b5179e"}
fig, axs = plt.subplots(1, 2, figsize=(10.4, 5.0))
for ax, tg, met, yl in ((axs[0], "pom", "top1", "Top-1 retrieval (pom)"), (axs[1], "iso", "nn_jaccard", "nn_jaccard (iso)")):
    ends = {}
    for f in COL:
        a = np.array([metr(d0, "d0", f, tg, s)[met] for s in STR[1:]]); b = np.array([metr(d1, "d1", f, tg, s)[met] for s in NFS[1:]])
        ax.errorbar([0, 1], [a.mean(), b.mean()], yerr=[a.std(ddof=1), b.std(ddof=1)], fmt="o-", color=COL[f], ms=6, capsize=3, lw=1.6, zorder=3)
        ends[f] = (a.mean(), b.mean())
    rng_ = max(max(v) for v in ends.values()) - min(min(v) for v in ends.values()); gap = 0.045 * rng_
    for j, (xpos, ha) in enumerate(((-0.06, "right"), (1.06, "left"))):
        ys = sorted(((v[j], f) for f, v in ends.items()))
        adj = [y for y, _ in ys]
        for i in range(1, len(adj)): adj[i] = max(adj[i], adj[i - 1] + gap)
        for (y, f), ya in zip(ys, adj):
            ax.text(xpos, ya, f"{f} {y:.3f}", color=DARK, fontsize=8.5, va="center", ha=ha)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["struct splits", "name-family splits"], fontsize=9.5)
    ax.set_xlim(-0.95, 1.95); ax.set_ylabel(yl); ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.suptitle("Struct vs name-family twin-free splits (wproc k=256; mean ± sd over s1..s4 of each)", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "svg"): fig.savefig(f"{RES}/figs/fig_namefam.{ext}", dpi=200)
print("figure done")
