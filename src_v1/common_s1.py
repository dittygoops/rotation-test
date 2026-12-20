"""Shared helpers for stage 1."""
import os, re, json, logging
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HOME"] = f"{ROOT}/data/hf_cache"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import numpy as np, pandas as pd

PROC = f"{ROOT}/data/processed"
FEAT = f"{ROOT}/data/features"
RES = f"{ROOT}/results"
LOGS = f"{ROOT}/logs"
for d in (FEAT, RES, f"{RES}/figs", LOGS):
    os.makedirs(d, exist_ok=True)

MODELS = {
    "base": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "inst": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}
MINILM = "sentence-transformers/all-MiniLM-L12-v1"


def get_logger(name):
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    if not lg.handlers:
        fmt = logging.Formatter("%(asctime)s %(message)s")
        for h in (logging.FileHandler(f"{LOGS}/{name}.log", mode="a"), logging.StreamHandler()):
            h.setFormatter(fmt)
            lg.addHandler(h)
    return lg


# ---- name cleaning (spec addendum) ----
_QUAL = re.compile(r",\s*\([^)]*\)-?\s*$")


def clean_prompt_name(s):
    if s is None or (isinstance(s, float) and np.isnan(s)) or s is pd.NA:
        return None
    s = str(s).strip()
    s = s.replace("(mixed isomers)", "")
    s = s.strip()
    while True:
        s2 = _QUAL.sub("", s).strip()
        if s2 == s:
            break
        s = s2
    s = s.replace("(mixed isomers)", "").strip()
    return s if s else None


def load_mols():
    m = pd.read_parquet(f"{PROC}/molecules.parquet")
    m["prompt_name"] = [clean_prompt_name(x) if isinstance(x, str) else None for x in m["name"]]
    return m


def load_targets():
    return {
        "pom": np.load(f"{PROC}/target_pom_exp1.npy"),
        "pom_exp2": np.load(f"{PROC}/target_pom_exp2.npy"),
        "iso": np.load(f"{PROC}/target_labels_isomap32.npy"),
    }


def variant_ids(m, variant):
    """mol_ids for each input variant. N_named = non-null name + non-NaN isomap + POM row (POM has no NaN rows)."""
    T = load_targets()
    ok = (~np.isnan(T["iso"]).any(1)) & (~np.isnan(T["pom"]).any(1))
    has_name = m["prompt_name"].notna().values
    has_cid = m["cid"].notna().values
    has_iupac = m["iupac"].notna().values
    sel = {"named": has_name, "id": has_cid, "iupac": has_iupac,
           "named_iupac": has_name & has_iupac}[variant] & ok
    return m["mol_id"].values[sel]


def snap_path(repo, rev):
    """Local snapshot dir of a pinned model (no network)."""
    p = f"{ROOT}/data/hf_cache/hub/models--{repo.replace('/', '--')}/snapshots/{rev}"
    assert os.path.isdir(p), p
    return p
