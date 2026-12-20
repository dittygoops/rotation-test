"""Shared helpers for stage 1 (and the v2 rerun, stage 1e).
Output locations (RT_VERSION must be v2; anything else raises):
  v2: features -> data/features_v2, changed processed files -> data/processed_v2 (unchanged ones are read from data/processed),
      results -> results/v2, figures -> results/v2/figs.
  v1 is reproduced by src_v1/, not by this module.
"""
import os, re, json, logging
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HOME"] = f"{ROOT}/data/hf_cache"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import numpy as np, pandas as pd

VERSION = os.environ.get("RT_VERSION", "v2")
if VERSION != "v2":
    raise RuntimeError("v1 is reproduced by src_v1/, not by RT_VERSION=v1")
PROC_V1 = f"{ROOT}/data/processed"                       # read-only for v2
V1_DIRS = (f"{ROOT}/data/features", f"{ROOT}/data/processed", f"{ROOT}/results")
PROC = f"{ROOT}/data/processed_v2"                       # outputs of v2 (changed files only)
FEAT = f"{ROOT}/data/features_v2"
RES = f"{ROOT}/results/v2"
CACHE_V = f"{ROOT}/data/cache/v2"
LOGS = f"{ROOT}/logs/v2"
FIGS = f"{RES}/figs"
for d in (PROC, FEAT, RES, FIGS, LOGS, CACHE_V):
    os.makedirs(d, exist_ok=True)

# processed files that must exist in PROC (v2); a missing one is an error, never a silent fallback to the v1 copy
REQUIRE_V2 = frozenset({"molecules.parquet", "splits_namefam.parquet", "splits_namefam20.parquet"})


def guard_write(path):
    """Writing into a v1 location is a bug. Call this before writing any output file."""
    p = os.path.abspath(path)
    bad = (p.startswith(f"{ROOT}/data/features/") or p.startswith(f"{ROOT}/data/processed/")
           or (p.startswith(f"{ROOT}/results/") and not p.startswith(f"{ROOT}/results/v2/")))
    if bad:
        raise RuntimeError(f"refusing to write into a v1 location: {path}")
    return path


def pread(name):
    """Path of a processed file: the v2 copy if one exists, otherwise the unchanged v1 file (read only).
    Files in REQUIRE_V2 have no v1 fallback."""
    p2 = f"{PROC}/{name}"
    if os.path.exists(p2):
        return p2
    if name in REQUIRE_V2:
        raise FileNotFoundError(f"{p2} is required (v2 file); run the stage 1e builders")
    return f"{PROC_V1}/{name}"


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


# ---- name cleaning ----
# v1 rule (kept for the v1-vs-v2 change log only): strip ANY trailing ", (...)-" group. This also removed real substituents,
# e.g. "benzene, (1-ethoxyethoxy)-" became "benzene".
_QUAL_V1 = re.compile(r",\s*\([^)]*\)-?\s*$")


def clean_prompt_name_v1(s):
    if s is None or (isinstance(s, float) and np.isnan(s)) or s is pd.NA:
        return None
    s = str(s).strip().replace("(mixed isomers)", "").strip()
    while True:
        s2 = _QUAL_V1.sub("", s).strip()
        if s2 == s:
            break
        s = s2
    s = s.replace("(mixed isomers)", "").strip()
    return s if s else None


# v2 rule: strip only stereo/isomer qualifiers. A trailing ", (...)-" group is removed only if its content is made of stereo
# descriptors only: combinations of + - +- +/- (plus-minus sign) r s e z d l dl rs cis trans alpha beta, locants such as 2, 3a, 1r, 4ar, 3aalpha,
# commas, spaces, '*', quotes, and the words "mixed isomers" / "isomers".
_STEREO_TOK = re.compile(r"(?:\d+[ab]?(?:alpha|beta|rs|dl|cis|trans|[rsezdl])?|(?:alpha|beta)[rsez]?|rs|dl|cis|trans|mixed|isomers?|[rsezdl])")
_TRAIL_GROUP = re.compile(r",\s*\(([^)]*)\)-?\s*$")
_MIXED_TAIL = re.compile(r"(?:\s*\((?:mixed )?isomers\)|,?\s+mixed isomers)\s*$")
# CAS-style tail: "cas 123-45-6", "(cas no. 123-45-6)", "[123-45-6]", or a bare trailing registry number
_CAS_TAIL = re.compile(r"(?:[,\s]*[\(\[]?\s*(?:cas(?: reg(?:istry)?)?\.?(?: ?no\.?)?:? ?)\s*\d{2,7}-\d\d-\d\s*[\)\]]?|[,\s]+[\(\[]?\d{2,7}-\d\d-\d[\)\]]?)\s*$")


def is_stereo_only(content):
    c = content.lower().replace("\u00b1", "+").replace("'", "").replace("*", "")
    if not c.strip():
        return False
    if not re.fullmatch(r"[\s,+\-/a-z0-9]+", c):
        return False
    toks = [t for t in re.split(r"[\s,\-/+]+", c) if t]
    # pure punctuation such as "+-", "-" or "+/-" has no tokens and counts as stereo-only
    return all(_STEREO_TOK.fullmatch(t) for t in toks)


def clean_prompt_name(s):
    if s is None or (isinstance(s, float) and np.isnan(s)) or s is pd.NA:
        return None
    s = re.sub(r"\s+", " ", str(s)).strip()
    while True:
        s2 = s
        s2 = _MIXED_TAIL.sub("", s2).strip().rstrip(",").strip()
        s2 = _CAS_TAIL.sub("", s2).strip().rstrip(",").strip()
        mt = _TRAIL_GROUP.search(s2)
        if mt and is_stereo_only(mt.group(1)):
            s2 = s2[:mt.start()].strip()
        if s2 == s:
            break
        s = s2
    return s if s else None


# name type (same rule as stage 0 common.name_type; duplicated here because common.py needs `requests`)
_ALK = r"(?:n-|sec-|tert-|iso)?(?:methyl|ethyl|propyl|butyl|pentyl|hexyl|heptyl|octyl|nonyl|decyl|undecyl|dodecyl|phenyl|benzyl|vinyl|allyl)"
_SYS_RE = re.compile(r"\b" + _ALK + r"\b.*\b\w*(?:ate|oate|ol|al|one|ene|ane|ine|ide|ether)\b")


def name_type(s):
    if s is None or s == "" or (isinstance(s, float) and np.isnan(s)):
        return None
    if re.search(r"[0-9()\[\],]", s) or _SYS_RE.search(s):
        return "systematic"
    return "common"


_LEAD_GROUP = re.compile(r"^\(([^()]*)\)-?")


def strip_leading_stereo(s):
    """Repeatedly drop a leading '(...)-' or '(...)' group (one paren level) whose content is stereo-only."""
    s = s.strip()
    while True:
        mt = _LEAD_GROUP.match(s)
        if not (mt and is_stereo_only(mt.group(1))):
            return s
        s = s[mt.end():].strip()


def name_type_v2f(s):
    """Stage 1f name type: like name_type, but a leading stereo qualifier does not make a name systematic."""
    if s is None or (isinstance(s, float) and np.isnan(s)) or s is pd.NA:
        return None
    return name_type(strip_leading_stereo(s))


def load_mols():
    """molecules table. v2: data/processed_v2/molecules.parquet (built by s1e_names.py) already carries prompt_name (v2 cleaning)
    and name_type computed from the prompt name."""
    p = pread("molecules.parquet")
    m = pd.read_parquet(p)
    assert "prompt_name" in m.columns, "v2 needs data/processed_v2/molecules.parquet (run s1e_names.py first)"
    return m


def load_targets():
    return {
        "pom": np.load(f"{PROC_V1}/target_pom_exp1.npy"),
        "pom_exp2": np.load(f"{PROC_V1}/target_pom_exp2.npy"),
        "iso": np.load(f"{PROC_V1}/target_labels_isomap32.npy"),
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


def assert_fp32(model, label=""):
    """Every parameter and buffer must be float32 before extraction (v1's random-init model was not guaranteed to be)."""
    import torch
    bad = {str(p.dtype) for p in model.parameters() if p.dtype != torch.float32}
    badb = {str(b.dtype) for b in model.buffers() if b.is_floating_point() and b.dtype != torch.float32}
    assert not bad and not badb, f"{label}: non-fp32 parameters {bad} / buffers {badb}"
    return True


def load_lm(key, lg=None):
    """Load a pinned model from the LOCAL snapshot only. key 'base' | 'inst' | 'rand' (random init from the base config, seed 0, fp32).
    Returns (model, tokenizer, snapshot path); the model is float32 (asserted), on CPU, in eval mode."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
    repo, rev = MODELS["base" if key == "rand" else key]
    path = snap_path(repo, rev)
    if key == "rand":
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=False)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False, dtype=torch.float32)
        model = model.float()   # belt and braces: no-op when already fp32
    else:
        model = AutoModelForCausalLM.from_pretrained(path, use_safetensors=True, trust_remote_code=False, dtype=torch.float32)
    assert_fp32(model, key)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    if lg: lg.info(f"loaded {key} from {path}; all parameters/buffers float32 (asserted); first param dtype {next(model.parameters()).dtype}")
    return model.eval(), tok, path


# ---- reporting helpers (stage 1e): struct_s0 / namefam_s0 selected the layers, so the primary numbers use splits s1..s4 ----
def ms5(a, d=3):
    """Format a per-split array. Length 5 (s0..s4): primary = mean ± sd over s1..s4, with the 5-split mean in brackets.
    Any other length: plain mean ± sd."""
    a = np.asarray(a, float)
    if a.size == 5:
        p = a[1:][~np.isnan(a[1:])]
        if len(p) == 0: return "n/a"
        al = a[~np.isnan(a)]
        return f"{p.mean():.{d}f} ± {p.std(ddof=1) if len(p) > 1 else 0:.{d}f} [5-split {al.mean():.{d}f}]"
    a = a[~np.isnan(a)]
    return "n/a" if len(a) == 0 else f"{a.mean():.{d}f} ± {a.std(ddof=1) if len(a) > 1 else 0:.{d}f}"


def cnt5(d, better=lambda x: x > 0):
    """'k/4 (k5/5)': splits with a positive delta among s1..s4 (primary) and among all five."""
    d = np.asarray(d, float)
    return f"{int(better(d[1:]).sum())}/{int((~np.isnan(d[1:])).sum())} ({int(better(d).sum())}/{int((~np.isnan(d)).sum())})"
