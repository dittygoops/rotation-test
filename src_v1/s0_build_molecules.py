"""Stage 0a: build molecules.parquet (names, CIDs, labels, metadata). Clusters are filled by s0_splits.py."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")

lg = get_logger("s0_build_molecules")
t0 = time.time()
df = pd.read_csv(GSLF_CSV)
label_names = list(df.columns[2:])
assert len(label_names) == 138
json.dump(label_names, open(f"{PROC}/label_names.json", "w"))


def canon(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None


df["canon_smiles"] = df.nonStereoSMILES.map(canon)
assert df.canon_smiles.notna().all()
lf = pd.read_csv(f"{RAW}/pyrfume/leffingwell/molecules.csv")
gs = pd.read_csv(f"{RAW}/pyrfume/goodscents/molecules.csv")
for t in (lf, gs):
    t["canon"] = t.IsomericSMILES.map(canon)


def first_by_canon(t):
    # Several source rows can be stereoisomers collapsing to one non-stereo SMILES; keep the first, log count.
    dup = t.canon.duplicated().sum()
    return t.drop_duplicates("canon").set_index("canon"), dup


lf_i, lf_dup = first_by_canon(lf)
gs_i, gs_dup = first_by_canon(gs)
lg.info(f"LF rows collapsing onto an earlier canonical SMILES: {lf_dup}; GS: {gs_dup}")

rows = []
for i, r in df.iterrows():
    c = r.canon_smiles
    l = lf_i.loc[c] if c in lf_i.index else None
    g = gs_i.loc[c] if c in gs_i.index else None
    cid, src = None, None
    for s, x in (("leffingwell", l), ("goodscents", g)):
        if x is not None and x.CID > 0:
            cid, src = int(x.CID), s
            break
    rows.append(dict(mol_id=i, in_lf=l is not None, in_gs=g is not None, cid=cid, cid_source=src,
                     lf_row=None if l is None else int(lf.index[lf.canon == c][0]),
                     name_lf=None if l is None else l["name"], name_gs=None if g is None else g["name"],
                     iupac_src=next((x.IUPACName for x in (l, g) if x is not None and isinstance(x.IUPACName, str)), None)))
m = pd.DataFrame(rows)
m["smiles"] = df.nonStereoSMILES
m["canon_smiles"] = df.canon_smiles
lg.info(f"matched LF {m.in_lf.sum()} GS {m.in_gs.sum()} both {(m.in_lf & m.in_gs).sum()} ; CIDs from sources {m.cid.notna().sum()}")

# PubChem SMILES -> CID for those still missing
miss = m[m.cid.isna()]
lg.info(f"PubChem SMILES lookups needed: {len(miss)}")
for k, (i, r) in enumerate(miss.iterrows()):
    resp = pubchem("/compound/smiles/cids/JSON", {"smiles": r.smiles})
    try:
        cids = resp["IdentifierList"]["CID"]
    except Exception:
        cids = []
    # CID 0 means "no match"; take the first real hit
    cids = [c for c in cids if c > 0]
    if cids:
        m.at[i, "cid"] = cids[0]
        m.at[i, "cid_source"] = "pubchem_smiles"
    if k % 200 == 0:
        lg.info(f"  lookup {k}/{len(miss)} {STATS}")
m["cid"] = m.cid.astype("Int64")

# PubChem titles + IUPAC names by CID, 100 per batch
cids = sorted(set(int(c) for c in m.cid.dropna()))
props = {}
for k in range(0, len(cids), 100):
    chunk = cids[k:k + 100]
    resp = pubchem(f"/compound/cid/{','.join(map(str, chunk))}/property/Title,IUPACName/JSON")
    if resp:
        for p in resp["PropertyTable"]["Properties"]:
            props[p["CID"]] = p
lg.info(f"property records: {len(props)} for {len(cids)} CIDs; {STATS}")
m["name_pubchem"] = m.cid.map(lambda c: props.get(int(c), {}).get("Title") if pd.notna(c) else None)
m["iupac_pc"] = m.cid.map(lambda c: props.get(int(c), {}).get("IUPACName") if pd.notna(c) else None)
m["iupac"] = m.iupac_pc.where(m.iupac_pc.notna(), m.iupac_src)
m = m.drop(columns=["iupac_pc", "iupac_src"])


def pick(r):
    for col, src in (("name_lf", "leffingwell"), ("name_pubchem", "pubchem"), ("name_gs", "goodscents")):
        v = r[col]
        if isinstance(v, str) and v.strip() and not is_identifier(v):
            return clean_name(v), src
    return None, None


pk = m.apply(pick, axis=1)
for c in ("name_lf", "name_pubchem", "name_gs"):
    lg.info(f"{c}: {m[c].map(lambda v: isinstance(v, str) and is_identifier(v)).sum()} identifier-like values (CAS/InChIKey/SCHEMBL...) skipped")
m["name"] = [p[0] for p in pk]
m["name_source"] = [p[1] for p in pk]
m["name_type"] = m.name.map(lambda s: name_type(s) if isinstance(s, str) else None)
m["iupac_type"] = m.iupac.map(lambda s: name_type(clean_name(s)) if isinstance(s, str) else None)

Y = df[label_names].values.astype(np.uint8)
m["labels"] = [list(map(int, row)) for row in Y]
m["n_labels"] = Y.sum(1)
m["cluster_id"] = -1  # filled by s0_splits.py


def murcko(smi):
    mol = Chem.MolFromSmiles(smi)
    sc = MurckoScaffold.GetScaffoldForMol(mol)
    if sc.GetNumAtoms() == 0:
        return ""
    return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc))


m["murcko"] = m.canon_smiles.map(murcko)
np.save(f"{PROC}/labels138.npy", Y)
m.to_parquet(f"{PROC}/molecules.parquet", index=False)

lg.info(f"CIDs total {m.cid.notna().sum()} by source {m.cid_source.value_counts().to_dict()}")
lg.info(f"name_source {m.name_source.value_counts(dropna=False).to_dict()}")
lg.info(f"name_type {m.name_type.value_counts(dropna=False).to_dict()}")
rng = np.random.RandomState(0)
for t in ("common", "systematic"):
    names = m.name[m.name_type == t].tolist()
    lg.info(f"--- 40 random {t} names ---")
    for n in rng.choice(names, min(40, len(names)), replace=False):
        lg.info(f"  {n}")
lg.info(f"PubChem stats {STATS}; runtime {time.time()-t0:.0f}s")
