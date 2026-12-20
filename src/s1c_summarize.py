"""Stage 1c part 2 and 3: tables from the per-query file (results/s1c_summary.md) and fig_rootfree.
Primary = mean ± sd over struct s1..s4 (s0 selected the layers), 5-split mean in brackets. Paired deltas get a per-split bootstrap 95% CI over test molecules
(1,000 resamples, seed 0, same resampling scheme as s1b.boot_delta) and the number of splits with delta > 0."""
import os, sys, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s1c_perquery as pq          # letters_cos, constants (importing it also loads the s1b helpers)
from common_s1 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STRUCT = pq.STRUCT
mols = pq.mols
BEST = pq.BEST
FIGS = f"{RES}/figs"
df = pd.read_parquet(f"{RES}/s1c_perquery.parquet")
MET = ["top1", "top5", "nn_jaccard", "miss_overlap"]

# ---------------- per-query access ----------------
_cache = {}
def getq(fs, target, split, k=256, method="wproc"):
    key = (fs, target, split, k, method)
    if key not in _cache:
        x = df[(df.feature_set == fs) & (df.target == target) & (df.split == split) & (df.k == k) & (df.method == method)]
        _cache[key] = x.sort_values("mol_id").reset_index(drop=True)
    return _cache[key]

def mvals(rank, jac, jac5):
    miss = rank > 1
    return {"top1": float((rank <= 1).mean()), "top5": float((rank <= 5).mean()), "nn_jaccard": float(jac.mean()),
            "miss_overlap": float(jac[miss].mean()) if miss.any() else np.nan,
            "top5_overlap": float(jac5.mean()), "n_miss": int(miss.sum()), "n": int(len(rank))}

def metrics_of(x, sel=None):
    if sel is not None: x = x[sel(x)]
    if len(x) == 0: return {m: np.nan for m in MET + ["top5_overlap", "n_miss", "n"]} | {"n": 0}
    return mvals(x["rank"].values, x["jac_nn"].values.astype(np.float64), x["jac_top5_mean"].values.astype(np.float64))

ms = ms5   # primary = mean ± sd over struct_s1..s4, [5-split mean] alongside

# ---------------- paired bootstrap ----------------
def _stat(m, rank, jac, idx=None):
    miss = (rank > 1).astype(float)
    if m == "top1": v = (rank <= 1).astype(float)
    elif m == "top5": v = (rank <= 5).astype(float)
    elif m == "nn_jaccard": v = jac.astype(np.float64)
    if m != "miss_overlap":
        return v.mean() if idx is None else v[idx].mean(1)
    num, den = (jac * miss), miss
    with np.errstate(invalid="ignore", divide="ignore"):
        return num.sum() / den.sum() if idx is None else num[idx].sum(1) / den[idx].sum(1)

def paired(A, B, sel=None, n_boot=1000, seed=0):
    """A, B: per-query frames over the same test molecules. Returns {metric: (delta, lo, hi)} for the (optionally subset) queries."""
    assert np.array_equal(A["mol_id"].values, B["mol_id"].values)
    if sel is not None:
        s = sel(A).values; A, B = A[s], B[s]
    n = len(A)
    if n == 0: return {m: (np.nan, np.nan, np.nan) for m in MET}
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    ra, ja, rb, jb = A["rank"].values, A["jac_nn"].values, B["rank"].values, B["jac_nn"].values
    out = {}
    for m in MET:
        d = _stat(m, ra, ja, idx) - _stat(m, rb, jb, idx)
        out[m] = (_stat(m, ra, ja) - _stat(m, rb, jb), *np.nanpercentile(d, [2.5, 97.5]))
    return out

def delta_table(P, rows, label_cols=("row",), flag=None):
    """rows: list of (label tuple, list over splits of (d, lo, hi)). Prints mean ± sd, splits > 0 and per-split deltas with CIs."""
    P("| " + " | ".join(label_cols) + " | mean ± sd [5-split] | splits > 0 (s1..s4, all 5) | " + " | ".join(f"s{i}" for i in range(5)) + " |")
    P("|" + "---|" * (len(label_cols) + 2 + 5))
    for lab, per in rows:
        d = np.array([x[0] for x in per])
        P("| " + " | ".join(lab) + f" | {ms(d)} | {cnt5(d)} | " + " | ".join(f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]" for x in per) + " |")

out = []; P = out.append
HEAD = pq.HEADLINE
P("# Stage 1c summary\n")
P("Built from `results/s1c_perquery.parquet` (one row per config and test molecule). **Primary numbers: mean ± sd over struct_s1..s4** (struct_s0 selected the layers); the 5-split mean (s0..s4) is in brackets. "
  "wproc k=256 at the published struct_s0-best layers (`results/s1b_best_layers.json`) unless stated. Ranking is always among all test molecules of the split.\n\n"
  "Definitions: `top1` = share of queries with half-rank <= 1; `top5` = share with half-rank <= 5; `nn_jaccard` = mean Jaccard (138 labels) of the true molecule and the top-1 retrieved molecule; "
  "`miss_overlap` = mean of that Jaccard over queries whose half-rank is > 1 (top-1 wrong); `top5_overlap` = mean Jaccard to the 5 nearest retrieved test molecules; `n_miss` = mean number of missed queries per split. "
  "Paired deltas: per-split bootstrap 95% CI over test molecules (1,000 resamples, seed 0); `splits > 0` counts splits whose point delta is above 0. "
  "A delta of `miss_overlap` compares two different sets of missed queries, so it is less tightly paired than the others.\n")

# ---------------- 1. headline ----------------
P("## 1. Headline (wproc, k=256)\n")
for tg in ("pom", "iso"):
    P(f"### 1{'a' if tg == 'pom' else 'b'}. {tg} target\n")
    P("| row | layer | top1 | top5 | nn_jaccard | miss_overlap | top5_overlap | n_miss (of n_test) |\n|---|---|---|---|---|---|---|---|")
    for fs in HEAD:
        M = [metrics_of(getq(fs, tg, s)) for s in STRUCT]
        lay = BEST[fs][f"wproc_{tg}"] if fs in BEST else "-"
        P(f"| {fs} | {lay} | " + " | ".join(ms([m[k] for m in M]) for k in ("top1", "top5", "nn_jaccard", "miss_overlap", "top5_overlap")) +
          f" | {np.mean([m['n_miss'] for m in M]):.0f} of {np.mean([m['n'] for m in M]):.0f} |")
    P("")

# ---------------- 2. name type ----------------
common = lambda x: x["name_type"] == "common"
systematic = lambda x: x["name_type"] == "systematic"
SUBS = [("common", common), ("systematic", systematic)]

def abs_nametype(tg, fss, k=256, method="wproc"):
    P("| row | " + " | ".join(f"{m} {t}" for t in ("common", "systematic") for m in MET) + " | n common / systematic (mean) |")
    P("|---|" + "---|" * 9)
    for fs in fss:
        cells = []; ns = []
        for t, sel in SUBS:
            M = [metrics_of(getq(fs, tg, s, k, method), sel) for s in STRUCT]
            cells += [ms([m[x] for m in M]) for x in MET]; ns.append(np.mean([m["n"] for m in M]))
        P(f"| {fs} | " + " | ".join(cells) + f" | {ns[0]:.0f} / {ns[1]:.0f} |")
    P("")

def delta_rows(tg, A, B, subs, k=256, method="wproc"):
    rows = []
    for t, sel in subs:
        per = {s: paired(getq(A, tg, s, k, method), getq(B, tg, s, k, method), sel) for s in STRUCT}
        for m in MET:
            rows.append(((t, m), [per[s][m] for s in STRUCT]))
    return rows

P("## 2. Name type (wproc k=256)\n")
P("Metrics computed separately over common-name and systematic-name test molecules (ranking among all test molecules). miss_overlap here averages over missed queries inside the subset.\n")
for tg in ("pom", "iso"):
    P(f"### 2{'a' if tg == 'pom' else 'b'}. {tg}: every headline rung by name type\n")
    abs_nametype(tg, HEAD)
for tg in ("pom", "iso"):
    for A in ("base_A_mean", "inst_A_mean"):
        P(f"### 2c. {tg}: paired delta {A} minus letters_name, by name type\n")
        delta_table(P, delta_rows(tg, A, "letters_name", SUBS), ("subset", "metric"))
        P("")

# ---------------- 3. added value ----------------
P("## 3. Added value (ridge_concat), top5 and miss_overlap\n")
P("Same layout as the s1b added-value table: combination minus base alone (`base@named`), same molecules and split. Blocks, layers and ridge as in s1b.\n")
COMBOS = pq.s1b.COMBOS
names = []
for b, a in COMBOS:
    for n in (f"{b}@named", f"{b}+{a}"):
        if n not in names: names.append(n)
for tg in ("pom", "iso"):
    P(f"### 3a. Absolute scores, {tg} target (all test molecules)\n")
    P("| feature set | top1 | top5 | nn_jaccard | miss_overlap |\n|---|---|---|---|---|")
    for n in names:
        k = 256 if "@" in n else 512
        M = [metrics_of(getq(n, tg, s, k, "ridge_concat")) for s in STRUCT]
        P(f"| {n} | " + " | ".join(ms([m[x] for m in M]) for x in MET) + " |")
    P("")
for tg in ("pom", "iso"):
    for tlab, subs in (("overall", [("all", None)]), ("by name type", SUBS)):
        P(f"### 3b. {tg}: paired deltas (combination minus base alone), {tlab}\n")
        rows = []
        for b, a in COMBOS:
            for t, sel in subs:
                per = {s: paired(getq(f"{b}+{a}", tg, s, 512, "ridge_concat"), getq(f"{b}@named", tg, s, 256, "ridge_concat"), sel) for s in STRUCT}
                for m in ("top5", "miss_overlap"):
                    rows.append(((f"{b}+{a}", t, m), [per[s][m] for s in STRUCT]))
        delta_table(P, rows, ("combination", "subset", "metric"))
        P("")

# ---------------- 4. k=512 ----------------
P("## 4. k=512 version of table 2 (pom, base_A_mean vs letters_name)\n")
abs_nametype("pom", ["base_A_mean", "letters_name"], k=512)
P("Paired delta base_A_mean minus letters_name, k=512:\n")
delta_table(P, delta_rows("pom", "base_A_mean", "letters_name", SUBS, k=512), ("subset", "metric"))
P("")

# ---------------- 5. root-free common names ----------------
P("## 5. Root-free common names\n")
NAMED = pq._NAMED
nm = mols.loc[NAMED, "prompt_name"]
def grams(s, n):
    return {w[i:i + n] for w in re.findall(r"[a-z]+", s.lower()) for i in range(len(w) - n + 1)}
G = {n: {mid: grams(nm[mid], n) for mid in NAMED} for n in (5, 6)}
generic = {}
for n in (5, 6):
    cnt = {}
    for mid in NAMED:
        for g in G[n][mid]: cnt[g] = cnt.get(g, 0) + 1
    generic[n] = {g for g, c in cnt.items() if c > 0.01 * len(NAMED)}
P(f"Similarity measure: `max_letters_cos` = max cosine between a test name and any train name in the raw letters_name TF-IDF space (char_wb 1-4, min_df 2, sublinear tf, fit on train names of the split, L2-normalised, before SVD). "
  f"Strict rule: a common test name is root-free if none of its within-word lowercase letter n-grams (words = maximal letter runs) occurs in any train name, ignoring generic n-grams (occurring in more than 1% of the {len(NAMED)} named molecules, each name counted once): "
  f"{len(generic[5])} generic 5-grams, {len(generic[6])} generic 6-grams. Names with no non-generic n-gram at all (e.g. only short words) count as root-free (vacuous); their counts are given below.\n")

SUBSETS = {}     # split -> subset -> set of mol_ids (common test names)
INFO = {}
EX = []
for s in STRUCT:
    cos, nearest = pq.letters_cos(s)
    tr = pq.splits_tr(s); trids = NAMED[tr]; teids = NAMED[~tr]
    ctest = [m for m in teids if mols.loc[m, "name_type"] == "common"]
    cv = cos.loc[ctest].values; med = float(np.median(cv))
    sub = {"low": {m for m, c in zip(ctest, cv) if c < med}, "high": {m for m, c in zip(ctest, cv) if c >= med}}
    vac = {}
    for n in (5, 6):
        trg = set().union(*[G[n][m] for m in trids])
        sub[f"strict{n}"] = {m for m in ctest if not ((G[n][m] - generic[n]) & trg)}
        vac[n] = sum(1 for m in sub[f"strict{n}"] if not (G[n][m] - generic[n]))
    SUBSETS[s] = sub
    INFO[s] = dict(n_common=len(ctest), median=med, vac5=vac[5], vac6=vac[6], n_sys=int((mols.loc[teids, "name_type"] == "systematic").sum()))
    if s == "struct_s0":
        rng = np.random.default_rng(0)
        trg5 = set().union(*[G[5][m] for m in trids])
        def exs(label, ids, why=None):
            ids = sorted(ids); pick = rng.choice(len(ids), size=min(10, len(ids)), replace=False)
            for i in sorted(pick):
                m = ids[i]
                sh = sorted((G[5][m] - generic[5]) & trg5)[:4]
                EX.append((label, nm[m], nm[nearest[m]], f"{cos[m]:.2f}", ",".join(sh) if sh else "none"))
        allc = set(ctest)
        exs("strict-5 EXCLUDED (shares a non-generic 5-gram with train)", allc - sub["strict5"])
        exs("strict-5 INCLUDED (root-free)", sub["strict5"])
        exs("cos high half", sub["high"]); exs("cos low half", sub["low"])

P("### 5a. Subset sizes (common test names per split)\n")
P("| split | common test | median max_letters_cos | low half | high half | strict-5 | strict-6 | strict-5 vacuous | strict-6 vacuous | systematic test (reference) |\n|---|---|---|---|---|---|---|---|---|---|")
for s in STRUCT:
    i = INFO[s]; sb = SUBSETS[s]
    P(f"| {s} | {i['n_common']} | {i['median']:.3f} | {len(sb['low'])} | {len(sb['high'])} | {len(sb['strict5'])} | {len(sb['strict6'])} | {i['vac5']} | {i['vac6']} | {i['n_sys']} |")
small = [(s, k, len(SUBSETS[s][k])) for s in STRUCT for k in SUBSETS[s] if len(SUBSETS[s][k]) < 30]
P("\nSubsets below 30 molecules (flagged `*` in the tables below): " + (", ".join(f"{s} {k} (n={n})" for s, k, n in small) if small else "none") + ".\n")

P("### 5b. Examples (struct_s0, common test names with their most similar train name)\n")
P("| group | test name | most similar train name | max_letters_cos | shared non-generic 5-grams (first 4) |\n|---|---|---|---|---|")
for e in EX: P("| " + " | ".join(e) + " |")
P("")

RF_FS = ["base_A_mean", "inst_A_mean", "letters_name", "minilm_name", "rand_A_mean", "chem_fp"]
SUBNAMES = [("low half", "low"), ("high half", "high"), ("strict-5", "strict5"), ("strict-6", "strict6")]
def sel_of(split, key): return lambda x: x["mol_id"].isin(SUBSETS[split][key])
def per_split_metrics(fs, tg, key):
    return [metrics_of(getq(fs, tg, s), sel_of(s, key)) for s in STRUCT]

for tg in ("pom", "iso"):
    P(f"### 5c. {tg}: wproc k=256 on each common-name subset\n")
    P("| subset | feature set | top1 | top5 | nn_jaccard | miss_overlap | n per split (s0..s4) |\n|---|---|---|---|---|---|---|")
    for lab, key in SUBNAMES:
        for fs in RF_FS:
            M = per_split_metrics(fs, tg, key)
            ns = [m["n"] for m in M]
            flag = "*" if min(ns) < 30 else ""
            P(f"| {lab}{flag} | {fs} | " + " | ".join(ms([m[x] for m in M]) for x in MET) + f" | {ns} |")
    P("")
    P(f"### 5d. {tg}: paired deltas on each common-name subset\n")
    rows = []
    for lab, key in SUBNAMES:
        for A in ("base_A_mean", "inst_A_mean"):
            per = {s: paired(getq(A, tg, s), getq("letters_name", tg, s), sel_of(s, key)) for s in STRUCT}
            flag = "*" if min(len(SUBSETS[s][key]) for s in STRUCT) < 30 else ""
            for m in MET:
                rows.append(((lab + flag, f"{A} - letters_name", m), [per[s][m] for s in STRUCT]))
    delta_table(P, rows, ("subset", "pair", "metric"))
    P("")

P("### 5e. Sanity check: does the similarity measure capture the leak?\n")
P("letters_name top1 on the common-name low vs high half of `max_letters_cos` (pom and iso):\n")
P("| target | low half top1 | high half top1 | high - low (s1..s4) | splits with high > low (s1..s4, all 5) |\n|---|---|---|---|---|")
sanity = {}
for tg in ("pom", "iso"):
    lo = np.array([m["top1"] for m in per_split_metrics("letters_name", tg, "low")])
    hi = np.array([m["top1"] for m in per_split_metrics("letters_name", tg, "high")])
    sanity[tg] = (lo[1:].mean(), hi[1:].mean(), int((hi[1:] > lo[1:]).sum()))
    P(f"| {tg} | {ms(lo)} | {ms(hi)} | {hi[1:].mean() - lo[1:].mean():+.3f} | {cnt5(hi - lo)} |")
P("\n" + ("PASS: letters_name top1 is higher on the high-similarity half on pom, so the measure picks up the spelling leak."
          if sanity["pom"][1] > sanity["pom"][0] else
          "FAIL: letters_name top1 is NOT higher on the high-similarity half on pom, so the similarity measure does not capture the leak.") + "\n")
open(f"{RES}/s1c_summary.md", "w").write("\n".join(out))
print("wrote s1c_summary.md")

# ---------------- figure ----------------
DARK, GREY = "#191919", "#9c9c9c"
COL = {"base_A_mean": "#0b3d8c", "letters_name": "#f47230", "chem_fp": "#b5179e"}
GROUPS = [("common, low sim", lambda s: sel_of(s, "low")), ("common, high sim", lambda s: sel_of(s, "high")), ("systematic", lambda s: systematic)]
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.8))
for ax, tg, met, yl in ((axs[0], "pom", "top5", "Top-5 retrieval (pom)"), (axs[1], "iso", "nn_jaccard", "nn_jaccard (iso)")):
    offs = {"base_A_mean": -0.2, "letters_name": 0.0, "chem_fp": 0.2}
    for fs in ("base_A_mean", "letters_name", "chem_fp"):
        mu, sd = [], []
        for gi, (gl, mk) in enumerate(GROUPS):
            v = np.array([metrics_of(getq(fs, tg, s), mk(s))[met] for s in STRUCT[1:]])
            mu.append(v.mean()); sd.append(v.std(ddof=1))
        xs = np.arange(3) + offs[fs]
        ax.errorbar(xs, mu, yerr=sd, fmt="o", color=COL[fs], ms=6, capsize=3, lw=1.5, zorder=3)
        ax.text(xs[2] + 0.07, mu[2], fs, color=DARK, fontsize=9, va="center", ha="left")
    ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in GROUPS], fontsize=9)
    ax.set_xlim(-0.5, 3.0); ax.set_ylabel(yl); ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.suptitle("Common-name edge by similarity of the test name to train names (wproc k=256; mean ± sd over struct_s1..s4)", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "svg"): fig.savefig(f"{FIGS}/fig_rootfree.{ext}", dpi=200)
print("figure done")
