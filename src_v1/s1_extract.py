"""Extract last-token hidden states (all 29 hidden_states entries) for each run. Usage: s1_extract.py [run ...]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
lg = get_logger("s1_extract")

RUNS = {  # run: (model key, template, id variant)
    "base_A": ("base", "The smell of {name} is", "named"),
    "base_B": ("base", "{name}", "named"),
    "base_ID": ("base", "The smell of compound CID {cid} is", "id"),
    "base_IUPAC": ("base", "The smell of {iupac} is", "iupac"),
    "inst_A": ("inst", "The smell of {name} is", "named"),
    "inst_IUPAC": ("inst", "The smell of {iupac} is", "iupac"),
    "rand_A": ("rand", "The smell of {name} is", "named"),
}
m = load_mols().set_index("mol_id")

# name-cleaning log (spec addendum)
chg = m[(m["name"].notna()) & (m["name"] != m["prompt_name"])]
lg.info(f"name cleaning: {len(chg)} of {m['name'].notna().sum()} names changed; {m['prompt_name'].isna().sum()} have no prompt_name")
for i, r in chg.sample(min(20, len(chg)), random_state=0).iterrows():
    lg.info(f"  CLEAN {r['name']!r} -> {r['prompt_name']!r}")

dev = "mps"
want = sys.argv[1:] or list(RUNS)
loaded = {}


def get_model(key):
    if key in loaded:
        return loaded[key]
    loaded.clear()
    import gc; gc.collect(); torch.mps.empty_cache()
    if key == "rand":
        repo, rev = MODELS["base"]
        path = snap_path(repo, rev)
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=False)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    else:
        repo, rev = MODELS[key]
        path = snap_path(repo, rev)
        model = AutoModelForCausalLM.from_pretrained(path, use_safetensors=True, trust_remote_code=False, dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    model = model.to(dev).eval()
    loaded[key] = (model, tok)
    lg.info(f"loaded {key} from {path}; add_bos_token attr={getattr(tok,'add_bos_token',None)} bos_token={tok.bos_token}; "
            f"ids of 'The smell of vanillin is' = {tok('The smell of vanillin is').input_ids}")
    return loaded[key]


@torch.no_grad()
def embed(model, tok, text):
    ids = tok(text, return_tensors="pt").to(dev)
    out = model(**ids, output_hidden_states=True)
    hs = torch.stack([h[0, -1, :] for h in out.hidden_states])  # (29, 1536) last token
    return hs.float().cpu().numpy(), out.logits[0, -1]


for run in want:
    mk, tmpl, var = RUNS[run]
    path = f"{FEAT}/{run}.npy"
    if os.path.exists(path) and os.path.exists(f"{FEAT}/{run}_mol_ids.npy"):
        lg.info(f"{run}: exists, skipping"); continue
    ids = variant_ids(load_mols(), var)
    model, tok = get_model(mk)
    if run == "base_A":
        for w in ["vanillin", "limonene"]:
            _, lg_ = embed(model, tok, f"The smell of {w} is")
            top = torch.topk(lg_, 5)
            lg.info(f"SANITY base next tokens for 'The smell of {w} is': " +
                    ", ".join(f"{tok.decode([i])!r}:{torch.softmax(lg_,-1)[i].item():.3f}" for i in top.indices.tolist()))
    t0 = time.time()
    arr = np.lib.format.open_memmap(path + ".tmp.npy", mode="w+", dtype=np.float16, shape=(len(ids), 29, 1536))
    for j, mid in enumerate(ids):
        r = m.loc[mid]
        text = tmpl.format(name=r["prompt_name"], cid=(None if pd.isna(r["cid"]) else int(r["cid"])), iupac=r["iupac"])
        if j == 0: lg.info(f"{run} example text: {text!r}")
        h, _ = embed(model, tok, text)
        arr[j] = h.astype(np.float16)
        if j % 1000 == 0: lg.info(f"{run} {j}/{len(ids)} {time.time()-t0:.0f}s")
    arr.flush(); del arr
    wall = time.time() - t0
    a = np.load(path + ".tmp.npy", mmap_mode="r")
    mx, mn = float(a.max()), float(a.min()); nan = bool(np.isnan(a).any()); inf = bool(np.isinf(a).any())
    lg.info(f"RUNSTAT {run}: n={len(ids)} max={mx:.2f} min={mn:.2f} anyNaN={nan} anyInf={inf} wall={wall:.0f}s")
    del a
    np.save(f"{FEAT}/{run}_mol_ids.npy", ids)
    os.replace(path + ".tmp.npy", path)
