"""Stage 1b summary tables (results/s1b_summary.md) and figures. Primary = mean ± sd over struct s1..s4 (s0 selected the layers), 5-split mean in brackets; best layers from
results/s1b_best_layers.json (chosen on struct_s0 only)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSVP = os.environ.get("S1B_CSV", f"{RES}/s1b_results.csv")
BEST = json.load(open(os.environ.get("S1B_BEST", f"{RES}/s1b_best_layers.json")))
OUTMD = os.environ.get("S1B_MD", f"{RES}/s1b_summary.md")
FIGS = os.environ.get("S1B_FIGS", f"{RES}/figs")
os.makedirs(FIGS, exist_ok=True)
df = pd.read_csv(CSVP)
df["layer"] = df["layer"].fillna(-1).astype(int)
df = df.drop_duplicates(["feature_set", "layer", "target", "split", "k", "method", "control", "metric"])
idx = df.set_index(["feature_set", "layer", "target", "split", "k", "method", "control", "metric"])
VAL, LO, HI = idx["value"], idx["ci_lo"], idx["ci_hi"]
STRUCT = [f"struct_s{i}" for i in range(5)]
LLM = ["base_A", "base_A_mean", "inst_A", "inst_A_mean", "rand_A", "rand_A_mean", "base_B", "base_ID", "base_IUPAC", "inst_IUPAC"]

def get(series, fs, layer, target, split, k, method, metric, control="none"):
    try: return float(series.loc[(fs, layer, target, split, k, method, control, metric)])
    except KeyError:
        if k == 512 and fs.startswith("minilm"):   # MiniLM is 384-d, so k=512 was capped to 384
            return get(series, fs, layer, target, split, 384, method, metric, control)
        return np.nan

def vals(fs, layer, target, splits, k, method, metric, control="none"):
    return np.array([get(VAL, fs, layer, target, s, k, method, metric, control) for s in splits])

ms = ms5   # primary = mean ± sd over struct_s1..s4; [5-split mean] alongside (struct_s0 selected the layers)

def bl(fs, target):   # wproc best layer for an LLM run (-1 for non-LLM feature sets); target 'pom' or 'iso'
    return BEST[fs][f"wproc_{target}"] if fs in LLM else -1

def blp(fs, target):  # plain-Procrustes best layer
    return BEST[fs][f"procrustes_{target}"] if fs in LLM else -1

def depth(l): return "-" if l < 0 else f"{l} ({l/28:.2f})"

def W(fs, target, metric, splits=STRUCT, k=256, layer=None):
    return vals(fs, bl(fs, target) if layer is None else layer, target, splits, k, "wproc", metric)

out = []; P = out.append
P("# Stage 1b summary\n")
P("**Primary numbers: mean ± sd over struct_s1..s4** (struct_s0 is the layer-selection split); the 5-split mean (s0..s4) is in brackets. Best layers chosen on struct_s0 only, per run and per target "
  "(pom: wproc top1 at k=256; iso: wproc nn_jaccard at k=256). wproc = Procrustes on train-std-whitened PCA-k components; Y is centered, not whitened. "
  "Retrieval is among all held-out molecules of the split (about 1000, chance1 about 0.001).\n")

# ---------- 1. headline ----------
ROWS = [("shuffled control (base_A, best layers)", "SHUF"), ("rand_A", "rand_A"), ("rand_A_mean", "rand_A_mean"), ("letters_name", "letters_name"),
        ("letters_iupac", "letters_iupac"), ("base_ID", "base_ID"), ("minilm_name", "minilm_name"), ("minilm_A", "minilm_A"), ("chem_fp", "chem_fp"),
        ("base_A", "base_A"), ("base_A_mean", "base_A_mean"), ("inst_A", "inst_A"), ("inst_A_mean", "inst_A_mean"),
        ("base_B", "base_B"), ("base_IUPAC", "base_IUPAC"), ("inst_IUPAC", "inst_IUPAC")]
def hv(fs, tg, metric):
    if fs == "SHUF": return vals("base_A", bl("base_A", tg), tg, STRUCT, 256, "wproc", metric, "shuffled")
    return W(fs, tg, metric)
P("## 1. Headline (wproc, k=256)\n")
P("| row | pom top1 | pom top5 | pom rank_pct | pom nn_jaccard | pom dim_r | iso rank_pct | iso nn_jaccard | iso dim_r | best layer pom (depth) | best layer iso (depth) |")
P("|---|---|---|---|---|---|---|---|---|---|---|")
for lab, fs in ROWS:
    b = ("SHUF" == fs)
    P(f"| {lab} | " + " | ".join([ms(hv(fs, "pom", m)) for m in ("top1", "top5", "rank_pct", "nn_jaccard", "dim_r")] +
                                   [ms(hv(fs, "iso", m)) for m in ("rank_pct", "nn_jaccard", "dim_r")]) +
      f" | {depth(bl('base_A', 'pom')) if b else depth(bl(fs, 'pom'))} | {depth(bl('base_A', 'iso')) if b else depth(bl(fs, 'iso'))} |")
ch = np.nanmean(vals("chem_fp", -1, "pom", STRUCT, 256, "wproc", "nn_jaccard_chance")); orc = np.nanmean(vals("chem_fp", -1, "pom", STRUCT, 256, "wproc", "nn_jaccard_oracle"))
c1 = np.nanmean(vals("chem_fp", -1, "pom", STRUCT, 256, "wproc", "chance1"))
P(f"\nnn_jaccard chance (random distinct pair) = {ch:.3f}; oracle (best other test molecule) = {orc:.3f}; chance1 = {c1:.4f}; rank_pct chance = 0.5. "
  "Shuffled control: Y rows of train permuted (seed 0), base_A at its best layer for each target.\n")

# ---------- 2. plain vs whitened ----------
P("## 2. Plain vs whitened Procrustes, every rung\n")
P("Each protocol at its own struct_s0-best layer. pom: top1 at k=256 for both. iso: nn_jaccard, plain at k=32 (stage 1 primary), wproc at k=256.\n")
P("| rung | pom plain layer | pom plain top1 | pom wproc layer | pom wproc top1 | iso plain layer | iso plain nn_jaccard | iso wproc layer | iso wproc nn_jaccard |\n|---|---|---|---|---|---|---|---|---|")
RUNGS = [r for r in ["rand_A", "rand_A_mean", "letters_name", "letters_iupac", "base_ID", "minilm_name", "minilm_A", "chem_fp", "base_A", "base_A_mean",
                    "inst_A", "inst_A_mean", "base_B", "base_IUPAC", "inst_IUPAC"]]
for r in RUNGS:
    pl, wl = blp(r, "pom"), bl(r, "pom"); il, iwl = blp(r, "iso"), bl(r, "iso")
    P(f"| {r} | {depth(pl)} | {ms(vals(r, pl, 'pom', STRUCT, 256, 'procrustes', 'top1'))} | {depth(wl)} | {ms(W(r, 'pom', 'top1'))} | "
      f"{depth(il)} | {ms(vals(r, il, 'iso', STRUCT, 32, 'procrustes', 'nn_jaccard'))} | {depth(iwl)} | {ms(W(r, 'iso', 'nn_jaccard'))} |")
P("")

# ---------- 3. added value (Part D) ----------
COMBOS = ([("letters_name", a) for a in ["base_A", "base_A_mean", "inst_A", "rand_A", "rand_A_mean", "minilm_name"]] +
          [("chem_fp", a) for a in ["base_A", "base_A_mean", "letters_name", "minilm_name"]])
def dv(name, tg, metric, method, k):
    return np.array([get(VAL, name, -1, tg, s, k, method, metric) for s in STRUCT])
P("## 3. Added value (Part D)\n")
P("Blocks = train-fit PCA-256, whitened, concatenated; ridge with alpha from a 10% inner validation slice. LLM blocks use the run's wproc-pom best layer: " +
  ", ".join(f"{r} L{bl(r,'pom')}" for r in ["base_A", "base_A_mean", "inst_A", "rand_A", "rand_A_mean"]) +
  ". Each base alone is `base@named`, on the same molecules as its combinations (all 4,963 named molecules; chem_fp@named is chem_fp restricted to those).\n")
P("### 3a. Absolute scores (mean ± sd over struct s1..s4 [5-split mean])\n")
P("| feature set | pom top1 | pom rank_pct | pom nn_jaccard | pom dim_r | iso rank_pct | iso nn_jaccard | iso dim_r | auroc138 | auroc_lf113 |\n|---|---|---|---|---|---|---|---|---|---|")
names = []
for base, add in COMBOS:
    for n in (f"{base}@named", f"{base}+{add}"):
        if n not in names: names.append(n)
for n in names:
    k = 256 if "@" in n else 512
    P(f"| {n} | " + " | ".join([ms(dv(n, "pom", m, "ridge_concat", k)) for m in ("top1", "rank_pct", "nn_jaccard", "dim_r")] +
                                 [ms(dv(n, "iso", m, "ridge_concat", k)) for m in ("rank_pct", "nn_jaccard", "dim_r")] +
                                 [ms(dv(n, "labels", m, "probe_concat", k)) for m in ("auroc138", "auroc_lf113")]) + " |")
P("")
def delta_arrays(name, metric):
    d = np.array([get(VAL, name, -1, "delta", s, 512, "paired_delta", metric) for s in STRUCT])
    lo = np.array([get(LO, name, -1, "delta", s, 512, "paired_delta", metric) for s in STRUCT])
    hi = np.array([get(HI, name, -1, "delta", s, 512, "paired_delta", metric) for s in STRUCT])
    return d, lo, hi
P("### 3b. Paired deltas (combination minus base alone, same molecules and split)\n")
P("Across splits: mean ± sd over s1..s4 [5-split mean], and the number of splits with delta > 0 as `k/4 (k5/5)` (s1..s4 and all five). Per split (s0..s4): delta [95% paired bootstrap CI over test molecules, 1,000 resamples, seed 0].\n")
for metric, lab in (("delta_top1", "pom top1"), ("delta_nn_jaccard", "pom nn_jaccard"), ("delta_auroc138", "auroc138")):
    P(f"**Delta {lab}**\n")
    P("| combination | mean ± sd [5-split] | splits > 0 (s1..s4, all 5) | " + " | ".join(f"s{i}" for i in range(5)) + " |\n|---|---|---|" + "---|" * 5)
    for base, add in COMBOS:
        n = f"{base}+{add}"; d, lo, hi = delta_arrays(n, metric)
        P(f"| {n} | {ms(d)} | {cnt5(d)} | " +
          " | ".join(f"{a:+.3f} [{l:+.3f}, {h:+.3f}]" for a, l, h in zip(d, lo, hi)) + " |")
    P("")

# ---------- 4. name types (Part E) ----------
P("## 4. Name-type subgroups (Part E)\n")
P("wproc k=256, pom target, struct splits, each run at its best pom layer. top1 and nn_jaccard are over the common-name or systematic-name test molecules (rank still among all test molecules).\n")
P("| feature set | layer | top1 common | top1 systematic | nn_jaccard common | nn_jaccard systematic |\n|---|---|---|---|---|---|")
for fs in ["base_A", "base_A_mean", "inst_A", "rand_A", "letters_name", "minilm_name", "chem_fp"]:
    P(f"| {fs} | {depth(bl(fs,'pom'))} | " + " | ".join(ms(W(fs, "pom", m)) for m in ("top1_common", "top1_systematic", "nn_jaccard_common", "nn_jaccard_systematic")) + " |")
P("\n**auroc138 delta by name type** (combination minus letters_name alone; probe trained on all train molecules, evaluated on the test subgroup; labels with >= 5 positives in the subgroup)\n")
for add in ("base_A", "base_A_mean"):
    n = f"letters_name+{add}"
    for t in ("common", "systematic"):
        metric = f"delta_auroc138_{t}"
        d, lo, hi = delta_arrays(n, metric)
        nl = np.array([get(VAL, n, -1, "delta", s, 512, "paired_delta", f"n_labels_{t}") for s in STRUCT])
        P(f"- {n}, {t}: mean ± sd {ms(d)}, splits > 0: {cnt5(d)}, labels used per split {nl.astype(int).tolist()}; per split " +
          ", ".join(f"{a:+.3f} [{l:+.3f}, {h:+.3f}]" for a, l, h in zip(d, lo, hi)))
P("")

# ---------- 5. k sweep ----------
P("## 5. k sweep (wproc, best layer, struct mean)\n")
P("| feature set | layer pom | pom top1 k=64 | k=128 | k=256 | k=512 | layer iso | iso nn_jaccard k=32 | k=64 | k=256 |\n|---|---|---|---|---|---|---|---|---|---|")
for fs in ["base_A", "base_A_mean", "letters_name", "minilm_name", "chem_fp"]:
    P(f"| {fs} | {depth(bl(fs,'pom'))} | " + " | ".join(ms(W(fs, "pom", "top1", k=k)) for k in (64, 128, 256, 512)) +
      f" | {depth(bl(fs,'iso'))} | " + " | ".join(ms(W(fs, "iso", "nn_jaccard", k=k)) for k in (32, 64, 256)) + " |")
P("\n(minilm_name k=512 is capped at its 384 dimensions.)\n")

# ---------- 6. split comparison ----------
P("## 6. Split comparison (wproc k=256, best layer chosen on struct_s0)\n")
P("| feature set | struct (s1..s4 mean ± sd [5-split]) pom top1 | cluster_s0 | murcko_s0 | random_s0 | struct iso nn_jaccard (s1..s4 [5-split]) | cluster_s0 | murcko_s0 | random_s0 |\n|---|---|---|---|---|---|---|---|---|")
for fs in ["base_A", "base_A_mean", "letters_name", "chem_fp"]:
    cells = [ms(W(fs, "pom", "top1"))] + [ms(W(fs, "pom", "top1", [s])) for s in ("cluster_s0", "murcko_s0", "random_s0")]
    cells += [ms(W(fs, "iso", "nn_jaccard"))] + [ms(W(fs, "iso", "nn_jaccard", [s])) for s in ("cluster_s0", "murcko_s0", "random_s0")]
    P(f"| {fs} | " + " | ".join(cells) + " |")
P("\n(cluster/murcko/random are single splits, so no sd.)\n")
open(OUTMD, "w").write("\n".join(out))
print("wrote", OUTMD)

PRIM = STRUCT[1:]   # figures show mean ± sd over struct_s1..s4
# =============================== figures ===============================
C = {"base_A": "#257de0", "base_A_mean": "#0b3d8c", "inst_A": "#f47230", "rand_A": "#00b894"}
DARK, GREY = "#191919", "#9c9c9c"

def spread(ys, gap):
    """Nudge label y-positions apart (data units), keeping order."""
    order = np.argsort(ys); y = np.array(ys, float)[order]
    for i in range(1, len(y)):
        if y[i] - y[i - 1] < gap: y[i] = y[i - 1] + gap
    out_ = np.empty(len(ys)); out_[order] = y + (np.array(ys, float)[order].mean() - y.mean())
    return out_

def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)

def save(fig, name):
    for ext in ("png", "svg"): fig.savefig(f"{FIGS}/{name}.{ext}", dpi=200)
    plt.close(fig)

def layer_fig(target, metric, ylabel, title, fname, refs, extra_refs=(), below=()):
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ends = []
    for fs in ("base_A", "base_A_mean", "inst_A", "rand_A"):
        # layer 0 is a constant input for last-token runs (all prompts end in " is"), so omit it there; keep it for the mean run
        Ls = np.arange(0 if fs.endswith("mean") else 1, 29)
        M = np.array([vals(fs, l, target, PRIM, 256, "wproc", metric) for l in Ls])
        mu, sd = np.nanmean(M, 1), np.nanstd(M, 1, ddof=1)
        ax.fill_between(Ls / 28, mu - sd, mu + sd, color=C[fs], alpha=0.13, lw=0)
        ax.plot(Ls / 28, mu, color=C[fs], lw=2, ls="--" if fs.endswith("mean") else "-", label=fs)
        ends.append((fs, mu[-1]))
    for lab, v in list(refs) + list(extra_refs):
        ax.axhline(v, color=GREY, lw=1, ls="--", zorder=0)
    ylo, yhi = ax.get_ylim(); ax.set_ylim(min(ylo, 0), yhi * 1.05); ylo, yhi = ax.get_ylim()
    gap = (yhi - ylo) * 0.03
    allrefs = list(refs) + list(extra_refs)
    ry = spread([v for _, v in allrefs], gap)
    for (lab, v), y in zip(allrefs, ry):
        up = lab not in below   # a label can sit under its line where the curves above would collide with it
        ax.text(0.008, y + (gap * 0.15 if up else -gap * 0.15), lab, color="#6b6b6b", fontsize=8, va="bottom" if up else "top", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8), zorder=5)
    ey = spread([v for _, v in ends], gap * 1.5)
    for (fs, v), y in zip(ends, ey):
        ax.text(1.015, y, fs, color=DARK, fontsize=10, va="center", ha="left", clip_on=False)
    ax.set_xlim(0, 1); ax.set_xlabel("Relative depth (layer / 28)"); ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10.5); style(ax)
    ax.legend(loc="upper center", frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.13), ncol=4)
    fig.subplots_adjust(right=0.84, bottom=0.2)
    save(fig, fname)

def refs_for(target, metric):
    r = [(fs, np.nanmean(W(fs, target, metric, PRIM))) for fs in ("letters_name", "minilm_name", "chem_fp")]
    r.append(("shuffled", np.nanmean(vals("base_A", bl("base_A", target), target, PRIM, 256, "wproc", metric, "shuffled"))))
    return r

layer_fig("pom", "top1", "Top-1 retrieval (held-out, structure split)",
          "Whitened Procrustes (k=256) top-1 retrieval of OpenPOM embedding\nby relative depth (mean ± sd, struct_s1..s4; dashed blue = mean-pooled name tokens)",
          "fig_layers_wproc_pom", refs_for("pom", "top1"), below=("minilm_name",))
layer_fig("iso", "nn_jaccard", "nn_jaccard (label overlap of retrieved molecule)",
          "Whitened Procrustes (k=256), label Isomap target: Jaccard of retrieved molecule's labels\nby relative depth (mean ± sd, struct_s1..s4)",
          "fig_layers_wproc_iso", refs_for("iso", "nn_jaccard"), [("chance (random pair)", ch), ("oracle (best other molecule)", orc)])

# added value: dot (mean over splits) with across-split sd bar, individual splits as small gray dots
fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.0), sharey=True)
labels = [f"{b}+{a}" for b, a in COMBOS][::-1]
for ax, metric, xl in zip(axs, ("delta_auroc138", "delta_top1"), ("Delta auroc138 (combination - base alone)", "Delta pom top1 (combination - base alone)")):
    for j, n in enumerate(labels):
        d, _, _ = delta_arrays(n, metric); d = d[1:]; d = d[~np.isnan(d)]
        if len(d) == 0: continue
        col = "#257de0" if n.startswith("letters_name") else "#f47230"
        ax.scatter(d, np.full(len(d), j), s=10, color=GREY, zorder=2)
        ax.errorbar(d.mean(), j, xerr=d.std(ddof=1), fmt="o", color=col, ms=6, capsize=3, lw=1.5, zorder=3)
    ax.axvline(0, color=DARK, lw=1, zorder=1)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9, color=DARK)
    ax.set_xlabel(xl); ax.xaxis.grid(True, color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.suptitle("Added value of LLM / sentence-embedding blocks (mean ± sd across struct_s1..s4; gray dots = those single splits)", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "fig_added_value")

# slope chart: plain -> whitened pom top1 per rung
fig, ax = plt.subplots(figsize=(7.4, 6.2))
pairs = []
for r in RUNGS:
    p = np.nanmean(vals(r, blp(r, "pom"), "pom", PRIM, 256, "procrustes", "top1")); w = np.nanmean(W(r, "pom", "top1", PRIM))
    pairs.append((r, p, w))
    ax.plot([0, 1], [p, w], color=C.get(r, "#6b6b6b"), lw=1.6, marker="o", ms=4, zorder=2)
ax.set_ylim(-0.07, ax.get_ylim()[1]); ylo, yhi = ax.get_ylim(); gap = (yhi - ylo) * 0.03
for side, pos, ha, off in ((1, 0, "right", -0.03), (2, 1, "left", 0.03)):
    ys = spread([q[side] for q in pairs], gap)
    for q, y in zip(pairs, ys):
        ax.text(pos + off, y, f"{q[0]}  {q[side]:.3f}" if side == 1 else f"{q[side]:.3f}  {q[0]}", color=DARK, fontsize=8.5, va="center", ha=ha)
ax.set_xlim(-0.55, 1.55); ax.set_xticks([0, 1]); ax.set_xticklabels(["plain Procrustes", "whitened (wproc)"])
ax.set_ylabel("Top-1 retrieval of OpenPOM (k=256, struct mean)"); ax.set_title("Plain vs whitened Procrustes, each rung at its own best layer", loc="left", fontsize=10.5)
style(ax); ax.spines["bottom"].set_visible(True)
fig.tight_layout()
save(fig, "fig_plain_vs_whitened")
print("figures done")
