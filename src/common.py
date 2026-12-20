"""Shared helpers for stage 0. Scripts do sys.path.insert(0, dirname(__file__)) then import this."""
import os, re, json, time, hashlib, logging
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = f"{ROOT}/data/raw"
PROC = f"{ROOT}/data/processed"
CACHE = f"{ROOT}/data/cache/pubchem"
LOGS = f"{ROOT}/logs"
GSLF_CSV = f"{RAW}/openpom/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv"
for d in (PROC, CACHE, LOGS):
    os.makedirs(d, exist_ok=True)


def get_logger(name):
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(message)s")
    for h in (logging.FileHandler(f"{LOGS}/{name}.log", mode="w"), logging.StreamHandler()):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


# ---------------- PubChem PUG REST (only network use allowed) ----------------
PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_last = [0.0]
STATS = {"requests": 0, "cache_hits": 0, "failures": 0}


def pubchem(path, post_data=None):
    """GET (or POST form) a PUG REST path. Cached on disk, <=4 req/s, backoff on 429/503.
    Returns parsed JSON, or None for 404 (no match) / persistent failure."""
    key = hashlib.sha256((path + "|" + json.dumps(post_data, sort_keys=True)).encode()).hexdigest()
    cp = f"{CACHE}/{key}.json"
    if os.path.exists(cp):
        STATS["cache_hits"] += 1
        with open(cp) as f:
            return json.load(f)["resp"]
    url = PUG + path
    for attempt in range(6):
        wait = 0.25 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        STATS["requests"] += 1
        try:
            if post_data is None:
                r = requests.get(url, headers={"User-Agent": "rotation-test-research/0.1"}, timeout=60)
            else:
                r = requests.post(url, data=post_data, headers={"User-Agent": "rotation-test-research/0.1"}, timeout=60)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            resp = r.json()
        elif r.status_code == 404:
            resp = None  # PubChem: no match; cache it
        elif r.status_code in (429, 503, 504):
            time.sleep(2 ** attempt)
            continue
        else:
            break
        with open(cp, "w") as f:
            json.dump({"path": path, "resp": resp}, f)
        return resp
    STATS["failures"] += 1
    return None


# ---------------- name utilities ----------------
_ALK = r"(?:n-|sec-|tert-|iso)?(?:methyl|ethyl|propyl|butyl|pentyl|hexyl|heptyl|octyl|nonyl|decyl|undecyl|dodecyl|phenyl|benzyl|vinyl|allyl)"
_SYS_RE = re.compile(r"\b" + _ALK + r"\b.*\b\w*(?:ate|oate|ol|al|one|ene|ane|ine|ide|ether)\b")


def clean_name(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


def name_type(s):
    if s is None or s == "":
        return None
    if re.search(r"[0-9()\[\],]", s) or _SYS_RE.search(s):
        return "systematic"
    return "common"


# Database identifiers that sources sometimes put in their "name" field (CAS numbers, InChIKeys, SCHEMBL/NPC/DTXSID ids,
# FEMA numbers, bare digits). These are not names, so name selection skips them and falls through to the next source.
_ID_RE = re.compile(r"^(?:[a-z]{14}-[a-z]{10}-[a-z]|\d{2,7}-\d\d-\d|schembl\d+|npc\d+|dtxsid\d+|chembl\d+|fema no\.? ?\d+|cid ?\d+|\d+)$")


def is_identifier(s):
    return bool(_ID_RE.match(clean_name(s)))
