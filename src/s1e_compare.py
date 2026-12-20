"""Stage 1e Part F: results/v2/v1_vs_v2.md. Side-by-side v1 vs v2 tables. Reads v1 files (results/) read-only and v2 files (results/v2/).
All numbers are means over the primary splits (struct_s1..s4, or namefam_s1..s4); struct_s0 / namefam_s0 selected the layers.
A change is flagged with ** when |v2 - v1| > 0.01 (top1, top5, nn_jaccard, auroc, dim_r, deltas of those) or > 0.003 (rank_pct)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["RT_VERSION"] = "v2"
from common_s1 import *

R1, R2 = f"{ROOT}/results", f"{ROOT}/results/v2"
PRIM = [f"struct_s{i}" for i in range(1, 5)]; ALL5 = [f"struct_s{i}" for i in range(5)]
NF_PRIM = [f"namefam_s{i}" for i in range(1, 5)]; NF_ALL = [f"namefam_s{i}" for i in range(5)]
B1 = json.load(open(f"{R1}/s1b_best_layers.json")); B2 = json.load(open(f"{R2}/s1b_best_layers.json"))
LLM = ["base_A", "base_A_mean", "inst_A", "inst_A_mean", "rand_A", "rand_A_mean", "base_B", "base_ID", "base_IUPAC", "inst_IUPAC"]

def load(p):
    d = pd.read_csv(p); d["layer"] = d["layer"].fillna(-1).astype(int)
    d = d.drop_duplicates(["feature_set", "layer", "target", "split", "k", "method", "control", "metric"])
    return d.set_index(["feature_set", "layer", "target", "split", "k", "method", "control", "metric"])
C1, C2 = load(f"{R1}/s1b_results.csv"), load(f"{R2}/s1b_results.csv")
PQ1, PQ2 = pd.read_parquet(f"{R1}/s1c_perquery.parquet"), pd.read_parquet(f"{R2}/s1c_perquery.parquet")
ND1, ND2 = pd.read_parquet(f"{R1}/s1d_perquery.parquet"), pd.read_parquet(f"{R2}/s1d_perquery.parquet")

def g(C, fs, layer, tg, sp, k, method, metric, control="none"):
    try: return float(C["value"].loc[(fs, layer, tg, sp, k, method, control, metric)])
    except KeyError: return np.nan
def mean_over(C, fs, layer, tg, splits, k, method, metric, control="none"):
    return float(np.nanmean([g(C, fs, layer, tg, s, k, method, metric, control) for s in splits]))

def thr(metric): return 0.003 if metric == "rank_pct" else 0.01
def cell(v1, v2, metric, d=3):
    dl = v2 - v1
    flag = "**" if (not np.isnan(dl) and abs(dl) > thr(metric)) else ""
    return f"{v1:.{d}f} | {v2:.{d}f} | {dl:+.{d}f}{flag}"
FLAGS = []   # (table, row, metric, v1, v2)

out = []; P = out.append
P("# v1 vs v2 (stage 1e)\n")
P("v1 = original run (`results/`, `src_v1/`). v2 = rerun with the review fixes (`results/v2/`): fp32 random-init model, stereo-only name cleaning (names also determine the name type), exact PCA (`svd_solver=\"full\"`), "
  "train-median chem_fp imputation, `sub_fs` composition fix. Everything else is the same config. Namefam splits are rebuilt from the v2 prompt names with the same tau rule.\n")
P("**Primary numbers: mean over struct_s1..s4 (namefam_s1..s4)** for both versions (struct_s0 / namefam_s0 selected the layers; v1 numbers are recomputed on s1..s4 from the stored v1 results, so they differ slightly from the 5-split v1 summaries). "
  "Columns are `v1 | v2 | v2 - v1`. `**` marks a change with |delta| > 0.01 (top1, top5, nn_jaccard, auroc, dim_r and deltas of those) or > 0.003 (rank_pct). 5-split means are in section 7.\n")

# ---------------- 1. s1b headline ----------------
P("## 1. s1b headline (wproc k=256, each run at its own struct_s0-best layer)\n")
ROWS = [("shuffled control (base_A)", "SHUF"), ("rand_A", "rand_A"), ("rand_A_mean", "rand_A_mean"), ("letters_name", "letters_name"), ("letters_iupac", "letters_iupac"),
        ("base_ID", "base_ID"), ("minilm_name", "minilm_name"), ("minilm_A", "minilm_A"), ("chem_fp", "chem_fp"), ("base_A", "base_A"), ("base_A_mean", "base_A_mean"),
        ("inst_A", "inst_A"), ("inst_A_mean", "inst_A_mean"), ("base_B", "base_B"), ("base_IUPAC", "base_IUPAC"), ("inst_IUPAC", "inst_IUPAC")]
def hl(B, fs, tg):
    if fs == "SHUF": return B["base_A"][f"wproc_{tg}"]
    return B[fs][f"wproc_{tg}"] if fs in LLM else -1
def headline(splits, tag, record=True):
    for tg in ("pom", "iso"):
        P(f"### {tag} {tg}\n")
        mets = ("top1", "top5", "rank_pct", "nn_jaccard")
        P("| row | " + " | ".join(f"{m} v1 | {m} v2 | d" for m in mets) + " |")
        P("|---|" + "---|---|---|" * len(mets))
        for lab, fs in ROWS:
            cells = []
            for m in mets:
                ctl = "shuffled" if fs == "SHUF" else "none"; f = "base_A" if fs == "SHUF" else fs
                v1 = mean_over(C1, f, hl(B1, fs, tg), tg, splits, 256, "wproc", m, ctl)
                v2 = mean_over(C2, f, hl(B2, fs, tg), tg, splits, 256, "wproc", m, ctl)
                cells.append(cell(v1, v2, m))
                if record and abs(v2 - v1) > thr(m): FLAGS.append(("headline " + tg, lab, m, v1, v2))
            P(f"| {lab} | " + " | ".join(cells) + " |")
        P("")
headline(PRIM, "1.")
# ---------------- 2. best layers ----------------
P("## 2. Best layers (chosen on struct_s0 only)\n")
P("| run | pom wproc v1 | pom wproc v2 | iso wproc v1 | iso wproc v2 | pom plain v1 | pom plain v2 | iso plain v1 | iso plain v2 |\n|---|---|---|---|---|---|---|---|---|")
for r in LLM:
    cs = []
    for key in ("wproc_pom", "wproc_iso", "procrustes_pom", "procrustes_iso"):
        a, b = B1[r].get(key), B2[r].get(key); cs += [str(a), f"{b}{' **' if a != b else ''}"]
    P(f"| {r} | " + " | ".join(cs) + " |")
P("\n(`**` = the best layer moved.)\n")

# ---------------- 3. added value ----------------
P("## 3. Added-value deltas (ridge_concat, combination minus base alone, mean over struct_s1..s4)\n")
COMBOS = ([("letters_name", a) for a in ["base_A", "base_A_mean", "inst_A", "rand_A", "rand_A_mean", "minilm_name"]] +
          [("chem_fp", a) for a in ["base_A", "base_A_mean", "letters_name", "minilm_name"]])
def dm(C, name, metric, splits=PRIM): return np.array([g(C, name, -1, "delta", s, 512, "paired_delta", metric) for s in splits])
P("| combination | d top1 v1 | v2 | d | splits>0 v1 / v2 | d nn_jaccard v1 | v2 | d | splits>0 v1 / v2 | d auroc138 v1 | v2 | d | splits>0 v1 / v2 |\n|---|" + "---|" * 12)
for b, a in COMBOS:
    n = f"{b}+{a}"; cells = []
    for m in ("delta_top1", "delta_nn_jaccard", "delta_auroc138"):
        x1, x2 = dm(C1, n, m), dm(C2, n, m)
        cells.append(cell(np.nanmean(x1), np.nanmean(x2), "top1") + f" | {int((x1>0).sum())}/4 / {int((x2>0).sum())}/4")
        if abs(np.nanmean(x2) - np.nanmean(x1)) > 0.01: FLAGS.append(("added value", n, m, np.nanmean(x1), np.nanmean(x2)))
    P(f"| {n} | " + " | ".join(cells) + " |")
P("")
P("### 3b. Trained minus random (combination with the trained run minus the same combination with the random-init control)\n")
def ab(C, name, tg, metric, k=512, method="ridge_concat", splits=PRIM):
    return np.array([g(C, name, -1, tg, s, k, method, metric) for s in splits])
P("| contrast | metric | v1 | v2 | d | splits>0 v1 / v2 |\n|---|---|---|---|---|---|")
for a, r in (("base_A", "rand_A"), ("base_A_mean", "rand_A_mean")):
    for lab, tg, met, meth in (("pom top1", "pom", "top1", "ridge_concat"), ("pom nn_jaccard", "pom", "nn_jaccard", "ridge_concat"), ("auroc138", "labels", "auroc138", "probe_concat")):
        x1 = ab(C1, f"letters_name+{a}", tg, met, method=meth) - ab(C1, f"letters_name+{r}", tg, met, method=meth)
        x2 = ab(C2, f"letters_name+{a}", tg, met, method=meth) - ab(C2, f"letters_name+{r}", tg, met, method=meth)
        P(f"| letters_name+{a} minus letters_name+{r} | {lab} | " + cell(np.nanmean(x1), np.nanmean(x2), "top1") + f" | {int((x1>0).sum())}/4 / {int((x2>0).sum())}/4 |")
        if abs(np.nanmean(x2) - np.nanmean(x1)) > 0.01: FLAGS.append(("trained minus random", f"letters_name+{a} - +{r}", lab, np.nanmean(x1), np.nanmean(x2)))
P("")

# ---------------- 4. common / systematic (struct, s1c per-query) ----------------
def pqm(df, fs, tg, sp, k=256, method="wproc", sel=None):
    x = df[(df.feature_set == fs) & (df.target == tg) & (df.split == sp) & (df.k == k) & (df.method == method)]
    n = len(x)
    if sel is not None: x = x[x.name_type == sel]
    r = x["rank"].values
    return dict(top1=float((r <= 1).mean()), top5=float((r <= 5).mean()), rank_pct=float(((r - 1) / (n - 1)).mean()), nn_jaccard=float(x["jac_nn"].astype(np.float64).mean()), n=len(x))
def pmean(df, fs, tg, splits, sel=None, **kw): 
    M = [pqm(df, fs, tg, s, sel=sel, **kw) for s in splits]
    return {m: float(np.mean([x[m] for x in M])) for m in M[0]}
P("## 4. Common vs systematic names, struct splits (s1c per-query; wproc k=256; ranking among all test molecules)\n")
_mol = load_mols()
N_TYPE_CHG = int(((_mol.name_type_v1 == "systematic") & (_mol.name_type == "common")).sum())
N_TYPE_ANY = int((_mol.name_type.notna() & (_mol.name_type != _mol.name_type_v1)).sum())
assert N_TYPE_CHG == N_TYPE_ANY, (N_TYPE_CHG, N_TYPE_ANY)   # all changes go systematic -> common
P(f"Point deltas (A minus letters_name), mean over struct_s1..s4. Name type is now computed from the prompt name, so the common/systematic subsets themselves changed ({N_TYPE_CHG} molecules move from systematic to common).\n")
DMET = ("top1", "top5", "nn_jaccard", "rank_pct")
def delta_block(df1, df2, splits, tag, pairs, tgs=("pom", "iso"), key="struct"):
    P("| target | pair | subset | " + " | ".join(f"{m} v1 | {m} v2 | d" for m in DMET) + " | splits>0 top1 v1 / v2 |\n|---|---|---|" + "---|---|---|" * len(DMET) + "---|")
    for tg in tgs:
        for A, Bn in pairs:
            for sub in (None, "common", "systematic"):
                cs = []
                per1 = {m: [] for m in DMET}; per2 = {m: [] for m in DMET}
                for s in splits:
                    a1, b1 = pqm(df1, A, tg, s, sel=sub), pqm(df1, Bn, tg, s, sel=sub)
                    a2, b2 = pqm(df2, A, tg, s, sel=sub), pqm(df2, Bn, tg, s, sel=sub)
                    for m in DMET: per1[m].append(a1[m] - b1[m]); per2[m].append(a2[m] - b2[m])
                for m in DMET:
                    v1, v2 = np.mean(per1[m]), np.mean(per2[m]); cs.append(cell(v1, v2, m))
                    if abs(v2 - v1) > thr(m): FLAGS.append((f"{tag} {tg}", f"{A}-{Bn} [{sub or 'all'}]", m, v1, v2))
                P(f"| {tg} | {A} - {Bn} | {sub or 'all'} | " + " | ".join(cs) + f" | {int((np.array(per1['top1'])>0).sum())}/4 / {int((np.array(per2['top1'])>0).sum())}/4 |")
delta_block(PQ1, PQ2, PRIM, "struct", [("base_A_mean", "letters_name"), ("inst_A_mean", "letters_name")])
P("")
# ---------------- 5. namefam ----------------
P("## 5. s1d name-family splits (wproc k=256; mean over namefam_s1..s4)\n")
P("### 5a. Headline\n")
HEAD = ["rand_A", "rand_A_mean", "base_A", "base_A_mean", "inst_A", "inst_A_mean", "letters_name", "letters_iupac", "minilm_name", "base_IUPAC", "chem_fp", "base_ID"]
for tg in ("pom", "iso"):
    P(f"**{tg}**\n")
    P("| row | " + " | ".join(f"{m} v1 | {m} v2 | d" for m in DMET) + " |\n|---|" + "---|---|---|" * len(DMET))
    for f in HEAD:
        a, b = pmean(ND1, f, tg, NF_PRIM), pmean(ND2, f, tg, NF_PRIM)
        P(f"| {f} | " + " | ".join(cell(a[m], b[m], m) for m in DMET) + " |")
        for m in DMET:
            if abs(a[m] - b[m]) > thr(m): FLAGS.append((f"namefam headline {tg}", f, m, a[m], b[m]))
    P("")
P("### 5b. Deltas against letters_name and added value (point deltas, mean over namefam_s1..s4)\n")
delta_block(ND1, ND2, NF_PRIM, "namefam", [("base_A_mean", "letters_name"), ("inst_A_mean", "letters_name")], key="namefam")
P("")
P("Added value (ridge_concat; combination minus base alone, and trained minus random):\n")
PAIRS = [("letters_name+base_A_mean", "letters_name@named"), ("letters_name+rand_A_mean", "letters_name@named"), ("chem_fp+base_A_mean", "chem_fp@named"),
         ("letters_name+base_A_mean", "letters_name+rand_A_mean")]
rk = lambda f: 256 if "@" in f else 512
P("| target | contrast | " + " | ".join(f"{m} v1 | {m} v2 | d" for m in DMET) + " | splits>0 top1 v1 / v2 |\n|---|---|" + "---|---|---|" * len(DMET) + "---|")
for tg in ("pom", "iso"):
    for A, Bn in PAIRS:
        per1 = {m: [] for m in DMET}; per2 = {m: [] for m in DMET}
        for s in NF_PRIM:
            for df, per in ((ND1, per1), (ND2, per2)):
                a, b = pqm(df, A, tg, s, rk(A), "ridge_concat"), pqm(df, Bn, tg, s, rk(Bn), "ridge_concat")
                for m in DMET: per[m].append(a[m] - b[m])
        cs = []
        for m in DMET:
            v1, v2 = np.mean(per1[m]), np.mean(per2[m]); cs.append(cell(v1, v2, m))
            if abs(v2 - v1) > thr(m): FLAGS.append((f"namefam added {tg}", f"{A} - {Bn}", m, v1, v2))
        P(f"| {tg} | {A} - {Bn} | " + " | ".join(cs) + f" | {int((np.array(per1['top1'])>0).sum())}/4 / {int((np.array(per2['top1'])>0).sum())}/4 |")
P("")

# ---------------- 6. conclusions ----------------
P("## 6. Do the four conclusions change?\n")
P("Rule (fixed here, applied identically to v1 and v2): a contrast is `positive` if its mean over the four primary splits is > 0 and at least 3 of 4 split deltas are > 0, `negative` if the mean is < 0 and at least 3 of 4 are < 0, otherwise `mixed`. "
  "A conclusion is `CHANGED` if the category differs between v1 and v2. Contrasts are point deltas on the primary metric (pom top1, iso nn_jaccard).\n")
def cat(x):
    x = np.asarray(x, float)
    if np.nanmean(x) > 0 and (x > 0).sum() >= 3: return "positive"
    if np.nanmean(x) < 0 and (x < 0).sum() >= 3: return "negative"
    return "mixed"
CH = []
def conc(name, x1, x2):
    c1, c2 = cat(x1), cat(x2)
    CH.append((name, c1, np.nanmean(x1), c2, np.nanmean(x2), "CHANGED" if c1 != c2 else "unchanged"))
def pq_delta(df, A, Bn, tg, splits, m, sel=None, k=256, method="wproc", kb=None, mb=None):
    return np.array([pqm(df, A, tg, s, k, method, sel)[m] - pqm(df, Bn, tg, s, kb or k, mb or method, sel)[m] for s in splits])
for tg, m in (("pom", "top1"), ("iso", "nn_jaccard")):
    x1 = np.array([g(C1, "base_A_mean", B1["base_A_mean"][f"wproc_{tg}"], tg, s, 256, "wproc", m) - g(C1, "letters_name", -1, tg, s, 256, "wproc", m) for s in PRIM])
    x2 = np.array([g(C2, "base_A_mean", B2["base_A_mean"][f"wproc_{tg}"], tg, s, 256, "wproc", m) - g(C2, "letters_name", -1, tg, s, 256, "wproc", m) for s in PRIM])
    conc(f"1. letters vs base_A_mean overall, struct, {tg} {m} (base_A_mean minus letters_name)", x1, x2)
for tg, m in (("pom", "top1"), ("pom", "top5"), ("iso", "nn_jaccard")):
    conc(f"2. common-name edge, struct, {tg} {m} (base_A_mean minus letters_name, common)", pq_delta(PQ1, "base_A_mean", "letters_name", tg, PRIM, m, "common"),
         pq_delta(PQ2, "base_A_mean", "letters_name", tg, PRIM, m, "common"))
    conc(f"2. common-name edge, namefam, {tg} {m} (base_A_mean minus letters_name, common)", pq_delta(ND1, "base_A_mean", "letters_name", tg, NF_PRIM, m, "common"),
         pq_delta(ND2, "base_A_mean", "letters_name", tg, NF_PRIM, m, "common"))
for m, lab in (("delta_top1", "pom top1"), ("delta_auroc138", "auroc138")):
    conc(f"3. added value over letters, trained: letters_name+base_A_mean minus letters_name, {lab}", dm(C1, "letters_name+base_A_mean", m), dm(C2, "letters_name+base_A_mean", m))
    conc(f"3. added value over letters, random control: letters_name+rand_A_mean minus letters_name, {lab}", dm(C1, "letters_name+rand_A_mean", m), dm(C2, "letters_name+rand_A_mean", m))
    t1 = ab(C1, "letters_name+base_A_mean", "pom" if m == "delta_top1" else "labels", "top1" if m == "delta_top1" else "auroc138", method="ridge_concat" if m == "delta_top1" else "probe_concat") - \
         ab(C1, "letters_name+rand_A_mean", "pom" if m == "delta_top1" else "labels", "top1" if m == "delta_top1" else "auroc138", method="ridge_concat" if m == "delta_top1" else "probe_concat")
    t2 = ab(C2, "letters_name+base_A_mean", "pom" if m == "delta_top1" else "labels", "top1" if m == "delta_top1" else "auroc138", method="ridge_concat" if m == "delta_top1" else "probe_concat") - \
         ab(C2, "letters_name+rand_A_mean", "pom" if m == "delta_top1" else "labels", "top1" if m == "delta_top1" else "auroc138", method="ridge_concat" if m == "delta_top1" else "probe_concat")
    conc(f"3. trained minus random (letters_name+base_A_mean minus letters_name+rand_A_mean), {lab}", t1, t2)
for m, lab in (("delta_top1", "pom top1"), ("delta_nn_jaccard", "pom nn_jaccard"), ("delta_auroc138", "auroc138")):
    conc(f"4. over chem_fp: chem_fp+base_A_mean minus chem_fp, {lab}", dm(C1, "chem_fp+base_A_mean", m), dm(C2, "chem_fp+base_A_mean", m))
for m in ("top1", "nn_jaccard"):
    conc(f"3. namefam: letters_name+base_A_mean minus letters_name, pom {m}", pq_delta(ND1, "letters_name+base_A_mean", "letters_name@named", "pom", NF_PRIM, m, k=512, method="ridge_concat", kb=256, mb="ridge_concat"),
         pq_delta(ND2, "letters_name+base_A_mean", "letters_name@named", "pom", NF_PRIM, m, k=512, method="ridge_concat", kb=256, mb="ridge_concat"))
    conc(f"4. namefam: chem_fp+base_A_mean minus chem_fp, pom {m}", pq_delta(ND1, "chem_fp+base_A_mean", "chem_fp@named", "pom", NF_PRIM, m, k=512, method="ridge_concat", kb=256, mb="ridge_concat"),
         pq_delta(ND2, "chem_fp+base_A_mean", "chem_fp@named", "pom", NF_PRIM, m, k=512, method="ridge_concat", kb=256, mb="ridge_concat"))
P("| conclusion / contrast | v1 category | v1 mean | v2 category | v2 mean | verdict |\n|---|---|---|---|---|---|")
for r in CH: P(f"| {r[0]} | {r[1]} | {r[2]:+.4f} | {r[3]} | {r[4]:+.4f} | {r[5]} |")
nch = [r for r in CH if r[5] == "CHANGED"]
P(f"\n{len(nch)} of {len(CH)} contrasts change category." + (" Changed: " + "; ".join(r[0] for r in nch) + "." if nch else " No conclusion changes category."))
P("")

# ---------------- 7. 5-split means ----------------
P("## 7. Same headline over all five splits (struct_s0..s4)\n")
headline(ALL5, "7.", record=False)

# ---------------- 8. flagged ----------------
P("## 8. Flagged changes in the tables above (|delta| > 0.01, rank_pct > 0.003)\n")
P(f"{len(FLAGS)} flagged cells (struct headline, added value, struct name-type deltas, namefam headline and deltas; the same cells are marked `**` above).\n")
P("| table | row | metric | v1 | v2 | d |\n|---|---|---|---|---|---|")
for t, r_, m, a, b in FLAGS: P(f"| {t} | {r_} | {m} | {a:.4f} | {b:.4f} | {b-a:+.4f} |")
open(f"{R2}/v1_vs_v2.md", "w").write("\n".join(out)); print("wrote", f"{R2}/v1_vs_v2.md", "flags", len(FLAGS), "changed", len(nch), "of", len(CH))
