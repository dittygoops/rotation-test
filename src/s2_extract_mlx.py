"""Stage 2: mean-pooled name-span hidden states for MLX (4-bit) runs. Same files, layout and meta as s2_extract.py.
Hidden states follow HF output_hidden_states for Qwen2: entry 0 = embeddings, entry i = decoder layer i output (i < n_layers),
last entry = final norm applied to the last layer output. The library's own layers, mask helper and norm are used.
Usage: .venv-mlx/bin/python -I s2_extract_mlx.py RUN [RUN ...]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
from common_s2 import RUNS, PREFIX, SUFFIX, to_fp16_checked, name_span, feat_paths


def load_mlx(path, fp32=False):
    """Load a local snapshot with mlx_lm (local path, no network). fp32=True casts every parameter to float32 (used for the HF match test)."""
    import mlx.core as mx
    from pathlib import Path
    from mlx_lm.utils import load_model
    model, _ = load_model(Path(path), lazy=False, strict=True)
    if fp32:
        model.set_dtype(mx.float32)
        mx.eval(model.parameters())
    return model


def hidden_states(model, ids):
    """list of n_layers+1 arrays (1, T, H), HF output_hidden_states convention. ids: python list of token ids."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    inner = model.model
    h = inner.embed_tokens(mx.array([ids]))
    mask = create_attention_mask(h, None)
    hs = [h]
    for layer in inner.layers:
        h = layer(h, mask, None)
        hs.append(h)
    hs[-1] = inner.norm(hs[-1])          # HF: the last entry is post final-norm; the pre-norm last layer output is not kept
    return hs


def extract_names(model, tok, names, lg=None):
    """Returns (float32 array (N, n_layers+1, hidden), list of span token counts). Upcast to float32 before the span mean."""
    import mlx.core as mx
    n_layers, H = model.args.num_hidden_layers, model.args.hidden_size
    L = n_layers + 1
    arr = np.zeros((len(names), L, H), np.float32)
    nsel = []
    t0 = time.time()
    for j, name in enumerate(names):
        text = PREFIX + name + SUFFIX
        a, b = len(PREFIX), len(PREFIX) + len(name)
        enc = tok(text, return_offsets_mapping=True)
        offs = [tuple(o) for o in enc["offset_mapping"]]
        sel = name_span(offs, a, b)
        assert sel, (text, offs)
        hs = hidden_states(model, enc["input_ids"])
        assert len(hs) == L
        sidx = mx.array(sel)
        pooled = mx.stack([h[0][sidx].astype(mx.float32).mean(0) for h in hs])
        mx.eval(pooled)
        arr[j] = np.array(pooled)
        nsel.append(len(sel))
        if lg and (j < 5 or j % 1000 == 0):
            lg.info(f"{j}/{len(names)} {time.time()-t0:.0f}s span={tok.decode([enc['input_ids'][i] for i in sel])!r}")
    return arr, nsel


def sanity_tokens(model, tok, k=5):
    import mlx.core as mx
    ids = tok(PREFIX + "vanillin" + SUFFIX)["input_ids"]
    logits = model(mx.array([ids]))[0, -1].astype(mx.float32)
    top = np.array(mx.argsort(logits)[-k:])[::-1]
    return [tok.decode([int(i)]) for i in top]


def main(argv):
    import mlx.core as mx, mlx_lm
    from transformers import AutoTokenizer
    lg = get_logger("s2_extract_mlx")
    for run in argv:
        if run not in RUNS:
            sys.exit(f"unknown run {run}")
        if RUNS[run]["backend"] != "mlx":
            sys.exit(f"{run}: backend {RUNS[run]['backend']} is not handled by the MLX extractor")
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
        path = snap_path(r["repo"], r["rev"])
        model = load_mlx(path)
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        act = str(model.model.embed_tokens.scales.dtype) if hasattr(model.model.embed_tokens, "scales") else str(model.model.embed_tokens.weight.dtype)
        lg.info(f"{run}: loaded {r['repo']}@{r['rev']} dtype {r['dtype']} init {r['init']} activation dtype {act}")
        t0 = time.time()
        arr, nsel = extract_names(model, tok, names, lg)
        wall = time.time() - t0
        sanity = sanity_tokens(model, tok)
        try:
            out, mx_ = to_fp16_checked(arr)
            stored = "float16"
        except OverflowError:
            out, mx_ = arr, [float(x) for x in np.abs(arr).max(axis=(0, 2))]
            stored = "float32"
            lg.info(f"{run}: fp16 overflow, storing float32")
        assert np.isfinite(out).all()
        meta = dict(run=run, repo=r["repo"], rev=r["rev"], dtype=r["dtype"], init=r["init"],
                    n_layers=int(model.args.num_hidden_layers), hidden=int(model.args.hidden_size), stored_dtype=stored,
                    max_abs_per_layer=mx_, span_tokens_mean=float(np.mean(nsel)), span_tokens_max=int(max(nsel)),
                    wall_s=wall, sanity_next_tokens=sanity, mlx_version=mx.__version__ if hasattr(mx, "__version__") else None,
                    mlx_lm_version=mlx_lm.__version__, activation_dtype=act)
        lg.info(f"RUNSTAT {run}: n={len(ids)} shape={out.shape} stored={stored} max={max(mx_):.2f} span mean={np.mean(nsel):.2f} wall={wall:.0f}s sanity={sanity}")
        tmp = npy + ".tmp.npy"
        np.save(guard_write(tmp), out)
        np.save(guard_write(idp), ids)
        with open(guard_write(metap), "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(tmp, npy)
        del model
        mx.clear_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
