"""Stage 1b Part C: mean-pooled hidden states over the name tokens.
Same models/prompt as base_A, inst_A, rand_A, but average over the tokens that cover {prompt_name}.
Usage: s1b_extract_mean.py [run ...]   (default: all three)"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
import torch
lg = get_logger("s1b_extract_mean")

RUNS = {"base_A_mean": "base", "inst_A_mean": "inst", "rand_A_mean": "rand"}
PREFIX, SUFFIX = "The smell of ", " is"
dev = "mps"
want = sys.argv[1:] or list(RUNS)
m = load_mols().set_index("mol_id")
ids = variant_ids(load_mols(), "named")  # same molecule set as base_A


def load(key):
    model, tok, path = load_lm(key, lg)   # rand = random-init network from the base config, seed 0, fp32 (asserted)
    model = model.to(dev).eval()
    assert_fp32(model, key + " on device")
    return model, tok


@torch.no_grad()
def embed_mean(model, tok, name):
    text = PREFIX + name + SUFFIX
    a, b = len(PREFIX), len(PREFIX) + len(name)  # character range of the name in the text
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")[0].tolist()
    # a token is in the span if its character range overlaps [a, b)
    sel = [i for i, (s, e) in enumerate(offs) if e > s and s < b and e > a]
    assert sel, (text, offs)
    out = model(**enc.to(dev), output_hidden_states=True)
    hs = torch.stack([h[0, sel, :].mean(0) for h in out.hidden_states])  # (29, 1536)
    return hs.float().cpu().numpy(), sel, enc["input_ids"][0].tolist(), text


for run in want:
    path = f"{FEAT}/{run}.npy"
    if os.path.exists(path) and os.path.exists(f"{FEAT}/{run}_mol_ids.npy"):
        lg.info(f"{run}: exists, skipping"); continue
    model, tok = load(RUNS[run])
    t0 = time.time()
    guard_write(path)
    arr = np.lib.format.open_memmap(path + ".tmp.npy", mode="w+", dtype=np.float16, shape=(len(ids), 29, 1536))
    nsel = []
    for j, mid in enumerate(ids):
        h, sel, tids, text = embed_mean(model, tok, m.loc[mid, "prompt_name"])
        arr[j] = h.astype(np.float16)
        nsel.append(len(sel))
        if j < 5:  # token-span examples for a human check
            lg.info(f"SPAN {run} {text!r}: tokens={[tok.decode([tids[i]]) for i in sel]} decoded_span={tok.decode([tids[i] for i in sel])!r}")
        if j % 1000 == 0: lg.info(f"{run} {j}/{len(ids)} {time.time()-t0:.0f}s")
    arr.flush(); del arr
    wall = time.time() - t0
    a = np.load(path + ".tmp.npy", mmap_mode="r")
    lg.info(f"RUNSTAT {run}: n={len(ids)} max={float(a.max()):.2f} min={float(a.min()):.2f} anyNaN={bool(np.isnan(a).any())} "
            f"anyInf={bool(np.isinf(a).any())} span_tokens mean={np.mean(nsel):.2f} max={max(nsel)} wall={wall:.0f}s")
    del a
    np.save(guard_write(f"{FEAT}/{run}_mol_ids.npy"), ids)
    os.replace(path + ".tmp.npy", path)
    del model; import gc; gc.collect(); torch.mps.empty_cache()
