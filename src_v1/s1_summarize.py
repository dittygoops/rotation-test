"""Stage 1 summaries and figures."""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv(f"{RES}/s1_results.csv")
df["layer"] = df["layer"].fillna(-1).astype(int)
STRUCT = [f"struct_s{i}" for i in range(5)]
LLM = ["base_A", "base_B", "base_ID", "base_IUPAC", "inst_A", "inst_IUPAC", "rand_A"]
idx = df.set_index(["feature_set", "layer", "target", "split", "k", "method", "control", "metric"])["value"]
idx = idx[~idx.index.duplicated()]
MAINK = {"pom": 256, "iso": 32}

def val(fs, layer, target, split, k, method, metric, control="none"):
    try: return float(idx.loc[(fs, layer, target, split, k, method, control, metric)])
    except KeyError:
        if k == 512 and fs.startswith("minilm"):  # 384-d features: k=512 was capped to the full dimension
            return val(fs, layer, target, split, 384, method, metric, control)
        return np.nan

def vals(fs, layer, target, splits, k, method, metric, control="none"):
    return np.array([val(fs, layer, target, s, k, method, metric, control) for s in splits])

def ms(a, d=3):
    a = a[~np.isnan(a)]
    if len(a) == 0: return "n/a"
    return f"{a.mean():.{d}f} ± {a.std(ddof=1) if len(a) > 1 else 0:.{d}f}"

def layers_of(fs):
    return sorted(df[df.feature_set == fs]["layer"].unique())

def best_layer(fs, target="pom", split="struct_s0", metric="top1"):
    if fs not in LLM: return -1
    sc = {l: val(fs, l, target, split, MAINK[target], "procrustes", metric) for l in layers_of(fs)}
    sc = {l: v for l, v in sc.items() if not np.isnan(v)}
    return max(sc, key=sc.get)

def depth(l): return "-" if l < 0 else f"{l} ({l/28:.2f})"

out = []
P = out.append
BL = {(f, t): best_layer(f, t) for f in LLM for t in ("pom", "iso")}

# ---------- headline ----------
ROWS = [("shuffled control (base_A, layers 0,4,..,28 pooled)", "SHUF"), ("rand_A (best layer)", "rand_A"), ("letters_name", "letters_name"),
        ("base_ID (best layer)", "base_ID"), ("minilm_name", "minilm_name"), ("minilm_A", "minilm_A"), ("chem_fp", "chem_fp"),
        ("base_A (best layer)", "base_A"), ("inst_A (best layer)", "inst_A"), ("base_B (best layer)", "base_B")]
def shuf(target, metric):
    per = []
    for s in STRUCT:
        v = [val("base_A", l, target, s, MAINK[target], "procrustes", metric, "shuffled") for l in range(0, 29, 4)]
        per.append(np.nanmean(v))
    return np.array(per)
def row_vals(fs, target, metric, splits=STRUCT):
    if fs == "SHUF": return shuf(target, metric) if splits == STRUCT else np.array([np.nan])
    return vals(fs, BL.get((fs, target), -1), target, splits, MAINK[target], "procrustes", metric)

P("# Stage 1 summary\n")
P("Means ± sd over the 5 struct splits (struct_s0..s4) unless noted. Best layer chosen on struct_s0 only (by Procrustes top1, k=256 for pom / k=32 for iso, per target). "
  "Retrieval is among all held-out molecules of the split (about 1000), so chance1 = 1/n_test ≈ 0.001.\n")
for tg in ("pom", "iso"):
    P(f"## Headline: target `{tg}`, Procrustes, k={MAINK[tg]}\n")
    P("| row | best layer (rel depth) | top1 | top5 | dim_r | chance1 |\n|---|---|---|---|---|---|")
    ch = np.mean([1 / val("minilm_name", -1, tg, s, MAINK[tg], "procrustes", "chance1") if False else val("minilm_name", -1, tg, s, MAINK[tg], "procrustes", "chance1") for s in STRUCT])
    for lab, fs in ROWS:
        l = BL.get((fs, tg), -1)
        P(f"| {lab} | {depth(l) if fs != 'SHUF' else '-'} | {ms(row_vals(fs, tg, 'top1'))} | {ms(row_vals(fs, tg, 'top5'))} | {ms(row_vals(fs, tg, 'dim_r'))} | {ch:.4f} |")
    P("")
P("Other LLM runs, best layer on struct_s0 (pom / iso top1, struct mean):\n")
P("| run | pom best layer | pom top1 | iso best layer | iso top1 |\n|---|---|---|---|---|")
for r in LLM:
    P(f"| {r} | {depth(BL[(r,'pom')])} | {ms(row_vals(r,'pom','top1'))} | {depth(BL[(r,'iso')])} | {ms(row_vals(r,'iso','top1'))} |")
P("")

# ---------- ridge vs procrustes ----------
P("## Ridge vs Procrustes, base_A at best layer\n")
P("| target | k | method | top1 | top5 | dim_r |\n|---|---|---|---|---|---|")
for tg in ("pom", "iso"):
    l = BL[("base_A", tg)]
    for k in ({"pom": [64, 256, 512], "iso": [32, 256]}[tg]):
        for mth in ("procrustes", "ridge"):
            P(f"| {tg} (L{l}) | {k} | {mth} | " + " | ".join(ms(vals("base_A", l, tg, STRUCT, k, mth, m)) for m in ("top1", "top5", "dim_r")) + " |")
P("")

# ---------- common vs systematic / IUPAC ----------
P("## Common vs systematic names (pom, k=256, Procrustes, struct splits)\n")
P("top1 among test molecules of each name_type (rank still among all test molecules).\n")
P("| feature set | layer | top1 all | top1 common | top1 systematic |\n|---|---|---|---|---|")
for fs in ("base_A", "base_B", "inst_A", "rand_A", "letters_name", "minilm_name", "chem_fp"):
    l = BL.get((fs, "pom"), -1)
    P(f"| {fs} | {depth(l)} | " + " | ".join(ms(vals(fs, l, "pom", STRUCT, 256, "procrustes", m)) for m in ("top1", "top1_common", "top1_systematic")) + " |")
nc = []
P("")
P("## Name vs IUPAC on molecules having both (struct splits, Procrustes; both-subset rows re-ranked within that subset)\n")
P("| feature set (both-subset) | layer | pom top1 | pom top5 | iso top1 | iso top5 |\n|---|---|---|---|---|---|")
for fs in ("base_A", "base_IUPAC", "letters_name", "letters_iupac"):
    l = BL.get((fs, "pom"), -1)
    n = fs + "@both"
    P(f"| {fs} | {depth(l)} | " + " | ".join([ms(vals(n, l, "pom", STRUCT, 256, "procrustes", "top1")), ms(vals(n, l, "pom", STRUCT, 256, "procrustes", "top5")),
        ms(vals(n, l, "iso", STRUCT, 32, "procrustes", "top1")), ms(vals(n, l, "iso", STRUCT, 32, "procrustes", "top5"))]) + " |")
P("\nFull-subset versions (own molecule subsets, own best layer):\n")
P("| feature set | layer | pom top1 | iso top1 |\n|---|---|---|---|")
for fs in ("base_A", "base_IUPAC", "inst_A", "inst_IUPAC", "letters_name", "letters_iupac"):
    P(f"| {fs} | {depth(BL.get((fs,'pom'),-1))} | {ms(row_vals(fs,'pom','top1'))} | {ms(row_vals(fs,'iso','top1'))} |")
P("")

# ---------- split comparison ----------
P("## Split comparison, base_A at its struct_s0-best layer (pom k=256; iso k=32)\n")
P("| split | pom top1 | pom top5 | pom dim_r | iso top1 | iso top5 | letters_name pom top1 |\n|---|---|---|---|---|---|---|")
lp, li = BL[("base_A", "pom")], BL[("base_A", "iso")]
for lab, sp in [("struct (mean of 5)", STRUCT), ("cluster_s0 (Butina)", ["cluster_s0"]), ("murcko_s0", ["murcko_s0"]), ("random_s0", ["random_s0"])]:
    P(f"| {lab} | {ms(vals('base_A', lp, 'pom', sp, 256, 'procrustes', 'top1'))} | {ms(vals('base_A', lp, 'pom', sp, 256, 'procrustes', 'top5'))} | "
      f"{ms(vals('base_A', lp, 'pom', sp, 256, 'procrustes', 'dim_r'))} | {ms(vals('base_A', li, 'iso', sp, 32, 'procrustes', 'top1'))} | "
      f"{ms(vals('base_A', li, 'iso', sp, 32, 'procrustes', 'top5'))} | {ms(vals('letters_name', -1, 'pom', sp, 256, 'procrustes', 'top1'))} |")
P("\n(cluster/murcko/random: single split, so no sd. Best layer was chosen on struct_s0, which is a different split from these.)\n")

# ---------- label probe ----------
P("## Label probe (ridge on PCA-256 -> binary labels), struct splits\n")
P("Rough context only: Text2Smell's Leffingwell table reports MoLFormer 0.84 and Claude Sonnet 4.5 0.79 AUROC (generated ratings, a different protocol, so the comparison is rough).\n")
P("| row | layer | auroc138 | #labels (mean) | auroc_lf113 | #labels (mean) |\n|---|---|---|---|---|---|")
for lab, fs in ROWS:
    if fs == "SHUF":
        P(f"| {lab} | - | 0.5 by construction (no shuffled probe run) | | | |"); continue
    l = BL.get((fs, "pom"), -1)
    a = vals(fs, l, "labels", STRUCT, 256, "probe", "auroc138"); b = vals(fs, l, "labels", STRUCT, 256, "probe", "auroc_lf113")
    na = vals(fs, l, "labels", STRUCT, 256, "probe", "n_labels_auroc138"); nb = vals(fs, l, "labels", STRUCT, 256, "probe", "n_labels_lf113")
    P(f"| {lab} | {depth(l)} | {ms(a)} | {np.nanmean(na):.0f} | {ms(b)} | {np.nanmean(nb):.0f} |")
P("\nBest-AUROC layer for base_A (struct mean over splits, pick by mean over the 5 splits: NOT the s0-only rule, shown for information):\n")
sc = {l: np.nanmean(vals("base_A", l, "labels", STRUCT, 256, "probe", "auroc138")) for l in layers_of("base_A")}
bl = max(sc, key=sc.get); P(f"- base_A auroc138 best layer {bl}: {sc[bl]:.3f}\n")

# ---------- k sweep ----------
P("## k sweep, base_A at best layer (struct splits)\n")
P("| target | k | method | top1 | top5 | dim_r |\n|---|---|---|---|---|---|")
for tg in ("pom", "iso"):
    l = BL[("base_A", tg)]
    for k in ({"pom": [64, 256, 512], "iso": [32, 256]}[tg]):
        for mth in ("procrustes", "ridge"):
            P(f"| {tg} (L{l}) | {k} | {mth} | " + " | ".join(ms(vals("base_A", l, tg, STRUCT, k, mth, m)) for m in ("top1", "top5", "dim_r")) + " |")
P("")

# ---------- exp2 ----------
P("## pom_exp2 robustness (struct_s0 only; same layer as the exp1 choice)\n")
P("| feature set | layer | target | k | Procrustes top1 | top5 | dim_r |\n|---|---|---|---|---|---|---|")
for fs in ("base_A", "letters_name", "chem_fp", "minilm_name"):
    l = BL.get((fs, "pom"), -1)
    for tg in ("pom", "pom_exp2"):
        for k in (64, 256, 512):
            P(f"| {fs} | {depth(l)} | {tg} | {k} | " + " | ".join(f"{val(fs, l, tg, 'struct_s0', k, 'procrustes', m):.3f}" for m in ("top1", "top5", "dim_r")) + " |")
sc2 = {l: val("base_A", l, "pom_exp2", "struct_s0", 256, "procrustes", "top1") for l in layers_of("base_A")}
b2 = max(sc2, key=lambda l: (np.nan_to_num(sc2[l], nan=-1)))
P(f"\nBest base_A layer on exp2 alone: {b2} (top1 {sc2[b2]:.3f}) vs exp1-chosen layer {BL[('base_A','pom')]} (exp2 top1 {sc2[BL[('base_A','pom')]]:.3f}).\n")

# ---------- CCA ----------
P("## CCA shared dimensions (sum of squared canonical correlations; X = PCA-50 of features, Y = PCA-50 of target, reg 1e-3 on standardized PCs; struct splits)\n")
P("Mascart et al. reference values: fine-tuned MiniLM vs POM about 15, DeepNose vs POM about 21. Those were computed in-sample on all molecules, so the comparable number here is `cca_train`, not `cca_heldout`.\n")
P("| feature set | layer | target | cca_train | cca_heldout |\n|---|---|---|---|---|")
for fs in ("base_A", "chem_fp", "minilm_name", "letters_name"):
    l = BL.get((fs, "pom"), -1)
    for tg in ("pom", "iso"):
        ll = BL.get((fs, tg), -1)
        P(f"| {fs} | {depth(ll)} | {tg} | {ms(vals(fs, ll, tg, STRUCT, MAINK[tg], 'procrustes', 'cca_train'), 2)} | {ms(vals(fs, ll, tg, STRUCT, MAINK[tg], 'procrustes', 'cca_heldout'), 2)} |")
P("")
open(f"{RES}/s1_summary.md", "w").write("\n".join(out))

# ================= figures =================
C = {"base_A": "#257de0", "inst_A": "#f47230", "rand_A": "#00b894"}
DARK, GREY = "#191919", "#9c9c9c"

def spread(ys, gap):
    """Nudge label y-positions apart (data units) keeping order."""
    order = np.argsort(ys); y = np.array(ys, float)[order]
    for i in range(1, len(y)):
        if y[i] - y[i - 1] < gap: y[i] = y[i - 1] + gap
    shift = (np.array(ys, float)[order].mean() - y.mean())
    out = np.empty(len(ys)); out[order] = y + shift
    return out

def layer_fig(target, metric, ylabel, title, fname, refs, chance=None):
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ends = []
    for fs in ("base_A", "inst_A", "rand_A"):
        Ls = np.array([l for l in layers_of(fs) if l >= 1])  # layer 0 omitted: constant input for prompts ending in " is"
        if target == "labels":
            M = np.array([vals(fs, l, "labels", STRUCT, 256, "probe", metric) for l in Ls])
        else:
            M = np.array([vals(fs, l, target, STRUCT, MAINK[target], "procrustes", metric) for l in Ls])
        mu, sd = np.nanmean(M, 1), np.nanstd(M, 1, ddof=1)
        ax.fill_between(Ls / 28, mu - sd, mu + sd, color=C[fs], alpha=0.15, lw=0)
        ax.plot(Ls / 28, mu, color=C[fs], lw=2, label=fs)
        ends.append((fs, mu[-1]))
    yr = ax.get_ylim()
    # reference lines
    rl = []
    for lab, v in refs:
        ax.axhline(v, color=GREY, lw=1, ls="--", zorder=0); rl.append((lab, v))
    ylo, yhi = ax.get_ylim(); ax.set_ylim(ylo, yhi + (yhi - ylo) * 0.06); ylo, yhi = ax.get_ylim()
    gap = (yhi - ylo) * 0.032
    ry = spread([v for _, v in rl], gap)
    for (lab, v), y in zip(rl, ry):
        ax.text(0.008, y + gap * 0.18, lab, color="#6b6b6b", fontsize=8, va="bottom", ha="left")
    ey = spread([v for _, v in ends], gap * 1.4)
    for (fs, v), y in zip(ends, ey):
        ax.text(1.015, y, fs, color=DARK, fontsize=10, va="center", ha="left", clip_on=False)
    ax.set_xlim(0, 1); ax.set_xlabel("Relative depth (layer / 28); layer 0 omitted (constant input)"); ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)
    ax.legend(loc="upper center", frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.subplots_adjust(right=0.86, bottom=0.2)
    for ext in ("png", "svg"):
        fig.savefig(f"{RES}/figs/{fname}.{ext}", dpi=200)
    plt.close(fig)

for tg in ("pom", "iso"):
    refs = []
    for fs in ("letters_name", "chem_fp", "minilm_name"):
        refs.append((fs, np.nanmean(vals(fs, -1, tg, STRUCT, MAINK[tg], "procrustes", "top1"))))
    refs.append(("shuffled control", np.nanmean(shuf(tg, "top1"))))
    layer_fig(tg, "top1", "Top-1 retrieval (held-out, structure split)",
              f"Procrustes top-1 retrieval of {'OpenPOM embedding' if tg=='pom' else 'label Isomap'}\nby relative depth (mean ± sd, 5 struct splits)", f"fig_layers_{tg}", refs)
refs = []
for fs in ("letters_name", "chem_fp", "minilm_name"):
    refs.append((fs, np.nanmean(vals(fs, -1, "labels", STRUCT, 256, "probe", "auroc138"))))
refs.append(("chance (0.5)", 0.5))
layer_fig("labels", "auroc138", "Macro AUROC, 138 labels (held-out, structure split)",
          "Label probe AUROC by relative depth\n(mean ± sd, 5 struct splits)", "fig_layers_auroc", refs)

# names bar chart
ax_pad = {"pom": 0.003, "iso": 0.0004}
fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=False)
for ax, tg in zip(axs, ("pom", "iso")):
    groups = ["common", "systematic"]; w = 0.36
    for j, (fs, col) in enumerate([("base_A", C["base_A"]), ("letters_name", "#9c9c9c")]):
        l = BL.get((fs, tg), -1)
        mu = [np.nanmean(vals(fs, l, tg, STRUCT, MAINK[tg], "procrustes", f"top1_{g}")) for g in groups]
        sd = [np.nanstd(vals(fs, l, tg, STRUCT, MAINK[tg], "procrustes", f"top1_{g}"), ddof=1) for g in groups]
        xs = np.arange(2) + (j - 0.5) * w
        ax.bar(xs, mu, w, yerr=sd, color=col, capsize=3, label=fs + (f" (L{l})" if l >= 0 else ""), error_kw=dict(lw=1, ecolor=DARK))
        for x, v, e in zip(xs, mu, sd): ax.text(x, v + e + ax_pad[tg], f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=DARK)
    ax.set_xticks(range(2)); ax.set_xticklabels(groups)
    ax.set_title(f"{'OpenPOM' if tg=='pom' else 'Label Isomap'} target", loc="left", fontsize=10)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)
    ax.set_ylabel("Top-1 retrieval (held-out, structure split)"); ax.set_ylim(0, ax.get_ylim()[1] * 1.3); ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Top-1 for base_A vs letters_name, by name type of the test molecule (mean ± sd, 5 struct splits)", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "svg"): fig.savefig(f"{RES}/figs/fig_names.{ext}", dpi=200)
plt.close(fig)
print("done")
