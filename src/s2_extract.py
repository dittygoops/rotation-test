"""Stage 2: mean-pooled name-span hidden states for any HF (torch) model in the registry.
Same prompt and pooling as s1b_extract_mean: mean over the tokens that cover {prompt_name} in "The smell of {prompt_name} is".
Usage: s2_extract.py RUN [RUN ...]
A run whose npy, mol_ids and meta all exist is skipped. A run whose npy exists without them (the stage 1 files) is refused, never overwritten."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
from common_s2 import RUNS, PREFIX, SUFFIX, to_fp16_checked, name_span, feat_paths

TORCH_DTYPE = {"fp32": "float32", "bf16": "bfloat16"}


def load_model(run, dev):
    """Load a registry run from the local snapshot only. Every parameter and buffer must have the registry dtype. Returns (model, tok)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
    r = RUNS[run]
    assert r["backend"] == "hf", f"{run}: not a torch run"
    dt = getattr(torch, TORCH_DTYPE[r["dtype"]])
    path = snap_path(r["repo"], r["rev"])
    if r["init"] == "random":
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=False)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False, dtype=dt)
    else:
        model = AutoModelForCausalLM.from_pretrained(path, use_safetensors=True, trust_remote_code=False, dtype=dt)
    bad = {str(p.dtype) for p in model.parameters() if p.dtype != dt}
    # HF keeps the rotary inv_freq buffer in float32 by design (casting it to bf16 would degrade the positions); allow only that
    badb = {f"{n}:{b.dtype}" for n, b in model.named_buffers() if b.is_floating_point() and b.dtype != dt
            and not (n.endswith("inv_freq") and b.dtype == torch.float32)}
    assert not bad and not badb, f"{run}: dtype mismatch, parameters {bad} buffers {badb}, expected {dt}"
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    return model.to(dev).eval(), tok


def extract_names(model, tok, names, dev, lg=None):
    """Returns (float32 array (N, num_hidden_layers+1, hidden_size), list of span token counts)."""
    import torch
    L, H = model.config.num_hidden_layers + 1, model.config.hidden_size
    arr = np.zeros((len(names), L, H), np.float32)
    nsel = []
    t0 = time.time()
    with torch.no_grad():
        for j, name in enumerate(names):
            text = PREFIX + name + SUFFIX
            a, b = len(PREFIX), len(PREFIX) + len(name)
            enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
            offs = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
            sel = name_span(offs, a, b)
            assert sel, (text, offs)
            out = model(**enc.to(dev), output_hidden_states=True)
            assert len(out.hidden_states) == L
            arr[j] = torch.stack([h[0, sel, :].float().mean(0) for h in out.hidden_states]).cpu().numpy()
            nsel.append(len(sel))
            if lg and (j < 5 or j % 1000 == 0):
                lg.info(f"{j}/{len(names)} {time.time()-t0:.0f}s span={tok.decode(enc['input_ids'][0][sel].tolist())!r}")
    return arr, nsel


def sanity_tokens(model, tok, dev, k=5):
    import torch
    enc = tok(PREFIX + "vanillin" + SUFFIX, return_tensors="pt").to(dev)
    with torch.no_grad():
        logits = model(**enc).logits[0, -1].float()
    return [tok.decode([i]) for i in logits.topk(k).indices.tolist()]


def main(argv):
    lg = get_logger("s2_extract")
    for run in argv:
        if run not in RUNS:
            sys.exit(f"unknown run {run}")
        if RUNS[run]["backend"] != "hf":
            sys.exit(f"{run}: backend {RUNS[run]['backend']} is not handled by the torch extractor")
    m = load_mols().set_index("mol_id")
    ids = variant_ids(load_mols(), "named")
    names = [m.loc[i, "prompt_name"] for i in ids]
    for run in argv:
        npy, idp, metap = feat_paths(run)
        if all(os.path.exists(p) for p in (npy, idp, metap)):
            lg.info(f"{run}: exists, skipping"); continue
        if os.path.exists(npy):
            sys.exit(f"{run}: {npy} exists without mol_ids/meta (a pre-stage-2 file); refusing to overwrite")
        r = RUNS[run]
        dev = "mps"
        model, tok = load_model(run, dev)
        lg.info(f"{run}: loaded {r['repo']}@{r['rev']} dtype {r['dtype']} init {r['init']}")
        t0 = time.time()
        arr, nsel = extract_names(model, tok, names, dev, lg)
        wall = time.time() - t0
        sanity = sanity_tokens(model, tok, dev) if r["init"] == "pretrained" else None
        try:
            out, mx = to_fp16_checked(arr)
            stored = "float16"
        except OverflowError:
            out, mx = arr, [float(x) for x in np.abs(arr).max(axis=(0, 2))]
            stored = "float32"
            lg.info(f"{run}: fp16 overflow, storing float32")
        assert np.isfinite(out).all()
        meta = dict(run=run, repo=r["repo"], rev=r["rev"], dtype=r["dtype"], init=r["init"],
                    n_layers=int(model.config.num_hidden_layers), hidden=int(model.config.hidden_size), stored_dtype=stored,
                    max_abs_per_layer=mx, span_tokens_mean=float(np.mean(nsel)), span_tokens_max=int(max(nsel)),
                    wall_s=wall, sanity_next_tokens=sanity)
        lg.info(f"RUNSTAT {run}: n={len(ids)} shape={out.shape} stored={stored} max={max(mx):.2f} span mean={np.mean(nsel):.2f} wall={wall:.0f}s sanity={sanity}")
        tmp = npy + ".tmp.npy"
        np.save(guard_write(tmp), out)
        np.save(guard_write(idp), ids)
        with open(guard_write(metap), "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(tmp, npy)
        del model
        import gc, torch; gc.collect(); torch.mps.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
