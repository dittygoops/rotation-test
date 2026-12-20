"""Stage 0f: write coverage_report.md from the processed outputs."""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np, pandas as pd

lg = get_logger("s0_report")
m = pd.read_parquet(f"{PROC}/molecules.parquet")
sr = json.load(open(f"{PROC}/split_report.json"))
ag = json.load(open(f"{PROC}/agreement.json"))
iso = json.load(open(f"{PROC}/isomap_info.json"))
pom = {}
for line in open(f"{LOGS}/s0_pom_targets.log"):
    mm = re.search(r"(exp\d): shape.*macro AUROC over (\d+) labels = ([\d.]+)", line)
    if mm:
        pom[mm.group(1)] = (mm.group(3), mm.group(2))
N = len(m)
named = m.name.notna()
o = []
w = o.append
w("# Stage 0 coverage report\n")
w("## Counts\n")
w(f"- Molecules: {N}")
w(f"- In Leffingwell: {m.in_lf.sum()}; in GoodScents: {m.in_gs.sum()}; in both: {(m.in_lf & m.in_gs).sum()}; in neither (only possible via OpenPOM's own curation): {(~m.in_lf & ~m.in_gs).sum()}")
w(f"- With a real PubChem CID: {m.cid.notna().sum()} (sources: {m.cid_source.value_counts().to_dict()}); without: {m.cid.isna().sum()}")
w(f"- With any usable name: {named.sum()} ({named.mean():.1%}); by source: {m.name_source.value_counts().to_dict()}")
w(f"- Name type: {m.name_type.value_counts().to_dict()}")
w(f"- With an IUPAC name: {m.iupac.notna().sum()} (iupac_type: {m.iupac_type.value_counts().to_dict()})")
w(f"- Names in each source field that are really database identifiers (CAS, InChIKey, SCHEMBL...) and were skipped: "
  f"LF {m.name_lf.map(lambda v: isinstance(v, str) and is_identifier(v)).sum()}, "
  f"PubChem {m.name_pubchem.map(lambda v: isinstance(v, str) and is_identifier(v)).sum()}, "
  f"GS {m.name_gs.map(lambda v: isinstance(v, str) and is_identifier(v)).sum()}\n")
nn = m[~named]
w(f"## Molecules with no name (dropped from LLM rungs): {len(nn)}\n")
for r in nn.head(10).itertuples():
    w(f"- mol_id {r.mol_id}: `{r.smiles}` (iupac: {r.iupac})")
w("")
sz = m.cluster_id.value_counts()
w("## Clusters and splits\n")
w(f"Butina (Morgan r2/2048, distance cutoff 0.6): {len(sz)} clusters, largest {sz.max()}, singletons {(sz == 1).sum()}.\n")
w("**struct_s0..s4 are the PRIMARY splits.** Their groups are connected components of the Tanimoto >= 0.7 graph, so no test molecule has a train neighbour at >= 0.7 by construction. The Butina centroid clusters (cluster_*) still leaked near-twins across cluster boundaries (10-31% of test molecules), so they are kept only as secondary splits.\n")
w("Leak check: share of test molecules whose nearest train molecule has Tanimoto >= 0.7 (lower = harder, less leaky).\n")
w("| split | train | test | test with near-twin in train (>=0.7) | median max sim | test frac common (of named) |")
w("|---|---|---|---|---|---|")
for k, v in sr.items():
    if k.startswith("_"):
        continue
    w(f"| {k} | {v['n_train']} | {v['n_test']} | {v['frac_test_maxsim_ge_0p7']:.1%} | {v['median_max_sim']:.3f} | {v['frac_test_common_of_named']:.1%} |")
w("")
w("## Smell-side targets\n")
for e, (a, n) in pom.items():
    w(f"- POM {e}: macro AUROC {a} over {n} labels (trained on 80% of this same data, so NOT held-out)")
w(f"- Isomap-32: n_neighbors used {iso['n_neighbors_used']}; NaN rows (zero-label molecules): {len(iso['nan_rows'])}\n")
w("## Human agreement ceiling (Leffingwell vs GoodScents)\n")
w(f"- Molecules in both: {ag['n_molecules_both']}; shared vocabulary: {ag['shared_vocab_size']} descriptors")
w(f"- Mean Cohen's kappa {ag['mean_kappa']:.3f} (median {ag['median_kappa']:.3f}, over {ag['n_kappa_defined']} descriptors)")
w(f"- Per-molecule Jaccard on shared vocabulary: mean {ag['jaccard_mean']:.3f}, median {ag['jaccard_median']:.3f}")
w(f"- AUROC ceiling (GS label predicting LF label, descriptors with >=20 positives in both): mean {ag['auroc_ceiling_mean']:.3f} over {ag['auroc_ceiling_n_descriptors']} descriptors\n")
w("## Name samples (random, seed 0)\n")
rng = np.random.RandomState(0)
for t in ("common", "systematic"):
    names = m.name[m.name_type == t].tolist()
    w(f"### 40 {t}\n")
    w("; ".join(rng.choice(names, 40, replace=False)) + "\n")
w("## Surprising / to know\n")
w("- Leffingwell's `name` field is a CAS number for several hundred molecules and GoodScents' for several hundred more; those were treated as missing names.")
w("- PubChem titles are sometimes registry junk (SCHEMBL..., NPC...); those were skipped too. Other odd names (e.g. 'fema no. 4566') may remain if not matching the identifier patterns.")
w("- `name_type == common` is a crude heuristic: trade names and esters like 'ethyl acetate' can land on either side.")
open(f"{PROC}/coverage_report.md", "w").write("\n".join(o))
lg.info("wrote coverage_report.md")
