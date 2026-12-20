"""Stage 1e step 1: v2 prompt names. Writes data/processed_v2/molecules.parquet (v1 file untouched) with
  prompt_name (v2 cleaning: only stereo/isomer qualifiers stripped), prompt_name_v1 (the v1 regex),
  name_type (computed from the PROMPT name the models see), name_type_v1 (the stage 0 type from the raw name).
Also logs every name that changes vs raw and every v1-to-v2 change, the collision check and the type-change count."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["RT_VERSION"] = "v2"
from common_s1 import *
lg = get_logger("s1e_names")

m = pd.read_parquet(f"{PROC_V1}/molecules.parquet")          # v1 file, read only
m = m.rename(columns={"name_type": "name_type_v1"})
m["prompt_name_v1"] = [clean_prompt_name_v1(x) if isinstance(x, str) else None for x in m["name"]]
m["prompt_name"] = [clean_prompt_name(x) if isinstance(x, str) else None for x in m["name"]]


def collisions(col):
    """Distinct molecules sharing a prompt name although their raw names differ."""
    res = []
    named = m[m["name"].notna()]
    for pn, g in named.groupby(col):
        if g["mol_id"].nunique() > 1 and g["name"].nunique() > 1:
            res.append((pn, g["mol_id"].tolist(), g["name"].tolist()))
    return res


c_v1 = collisions("prompt_name_v1")
c_strip = collisions("prompt_name")
# Hard constraint from the spec: distinct molecules must not share a prompt name unless their raw names were identical.
# Where stripping the stereo qualifier would merge two molecules (the qualifier is the only thing telling them apart),
# keep the raw name for the colliding molecules.
for pn, ids_, raws in c_strip:
    m.loc[m["mol_id"].isin(ids_), "prompt_name"] = m.loc[m["mol_id"].isin(ids_), "name"]
    lg.info(f"COLLISION RESOLVED (raw names kept) for {raws}")
c_after = collisions("prompt_name")
assert not c_after, c_after
_arch = f"{PROC}/archive_1e/molecules.parquet"
if not os.path.exists(_arch):
    raise FileNotFoundError(f"{_arch}: the prompt-name assert against the archive is mandatory (PROTOCOL A)")
_old = pd.read_parquet(_arch)
assert len(_old) == len(m) and (_old["mol_id"].values == m["mol_id"].values).all()
assert (m["prompt_name"].fillna("").values == _old["prompt_name"].fillna("").values).all(), "prompt names changed vs archive_1e"
m["name_type_1e"] = [name_type(x) for x in m["prompt_name"]]
m["name_type"] = [name_type_v2f(x) for x in m["prompt_name"]]
named = m[m["name"].notna()]

chg_raw = named[named["name"] != named["prompt_name"]]
chg_v = named[named["prompt_name"] != named["prompt_name_v1"]]
lg.info(f"{len(named)} named molecules; v2 changes {len(chg_raw)} names vs raw (v1 changed {int((named['name'] != named['prompt_name_v1']).sum())}); "
        f"{len(chg_v)} prompt names differ between v1 and v2; {int(named['prompt_name'].isna().sum())} named molecules with empty prompt name")
for _, r in chg_raw.iterrows():
    lg.info(f"CLEAN raw={r['name']!r} -> v2={r['prompt_name']!r}  (v1={r['prompt_name_v1']!r})")
for _, r in chg_v.iterrows():
    lg.info(f"V1->V2 raw={r['name']!r}: v1={r['prompt_name_v1']!r} -> v2={r['prompt_name']!r}")
out = named[(named["name"] != named["prompt_name"]) | (named["prompt_name"] != named["prompt_name_v1"])][["mol_id", "name", "prompt_name_v1", "prompt_name"]]
out = out.rename(columns={"name": "raw_name", "prompt_name": "prompt_name_v2"})
out["v1_to_v2_changed"] = out["prompt_name_v1"] != out["prompt_name_v2"]
out.to_csv(guard_write(f"{RES}/name_changes.csv"), index=False)

lg.info(f"COLLISION CHECK (distinct molecules, same prompt name, different raw names): v1 {len(c_v1)} prompt names covering "
        f"{sum(len(c[1]) for c in c_v1)} molecules; v2 after stripping {len(c_strip)} ({sum(len(c[1]) for c in c_strip)} molecules), after resolution {len(c_after)}")
lg.info(f"molecules whose RAW name is shared with another molecule (allowed): {int(named.duplicated('name', keep=False).sum())}")

tc = named[(named["name_type"] != named["name_type_v1"])]
trans = {f"{a}->{b}": int(n) for (a, b), n in tc.groupby(["name_type_v1", "name_type"]).size().items()}
lg.info(f"NAME TYPE: {len(tc)} of {len(named)} molecules change type v1 -> v2 (type computed from the prompt name); "
        f"v1 common {(named['name_type_v1']=='common').sum()} systematic {(named['name_type_v1']=='systematic').sum()}; "
        f"v2 common {(named['name_type']=='common').sum()} systematic {(named['name_type']=='systematic').sum()}; transitions {trans}")
lead = m[m["name"].notna() & (m["name_type"] != m["name_type_1e"])]
lg.info(f"LEADING STEREO: {len(lead)} molecules change type vs stage 1e")
for _, r in lead.iterrows():
    lg.info(f"  LEADING-STEREO TYPE prompt={r['prompt_name']!r}: {r['name_type_1e']} -> {r['name_type']}")
for _, r in tc.iterrows():
    lg.info(f"  TYPE raw={r['name']!r} prompt={r['prompt_name']!r}: {r['name_type_v1']} -> {r['name_type']}")
rep = dict(n_named=int(len(named)), n_changed_vs_raw=int(len(chg_raw)), n_v1_changed_vs_raw=int((named['name'] != named['prompt_name_v1']).sum()),
           n_v1_to_v2_changed=int(len(chg_v)), n_collisions_v1=len(c_v1), n_collision_molecules_v1=int(sum(len(c[1]) for c in c_v1)),
           n_collisions_after_stripping_v2=len(c_strip), collisions_after_stripping_v2=[dict(prompt_name=a, raw_names=c) for a, _, c in c_strip],
           n_collisions_final_v2=len(c_after), n_type_changed=int(len(tc)), n_type_changes_leading_stereo=int(len(lead)), type_transitions=trans)
json.dump(rep, open(guard_write(f"{RES}/name_cleaning_report.json"), "w"), indent=1)
m.to_parquet(guard_write(f"{PROC}/molecules.parquet"), index=False)
lg.info("wrote processed_v2/molecules.parquet")
