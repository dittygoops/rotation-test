"""Stage 2: mean-pooled name-span hidden states for MLX (4-bit) runs. Same files, layout and meta as s2_extract.py.
Hidden states follow HF output_hidden_states for Qwen2: entry 0 = embeddings, entry i = decoder layer i output (i < n_layers),
last entry = final norm applied to the last layer output. The library's own layers, mask helper and norm are used.
Usage: .venv-mlx/bin/python -I s2_extract_mlx.py RUN [RUN ...]"""
import os, sys, json, time, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
from common_s2 import RUNS, PREFIX, SUFFIX, name_span, feat_paths

HF15 = ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323")      # reference tokenizer (local cache only)


CACHE_LIMIT = 2 * 1024**3      # MLX buffer cache cap (bytes); numerics are unchanged, it only bounds retained freed buffers


def row_status(row_f32):
    """"ok" (finite, and finite after the float16 cast), "fp16_overflow" (finite in float32, not after the cast) or "nonfinite_input" (not finite in float32)."""
    row = np.asarray(row_f32, np.float32)
    if not np.isfinite(row).all():
        return "nonfinite_input"
    with np.errstate(over="ignore", invalid="ignore"):
        cast = row.astype(np.float16)
    return "ok" if np.isfinite(cast).all() else "fp16_overflow"


def disk_ok(need_bytes, free_bytes, reserve_bytes=2 * 1024**3):
    """True iff the free space covers the array plus 10% plus a reserve."""
    return free_bytes >= 1.1 * need_bytes + reserve_bytes


PREALLOC_BLOCK = 64 * 1024**2     # bytes written per step when preallocating the temp file


def prealloc(mm, block_bytes=PREALLOC_BLOCK):
    """Force real disk blocks for a freshly created (sparse) memmap by writing zeros in blocks, so a disk shortage fails here with an ordinary
    OSError instead of a SIGBUS later while rows are written. Every row is overwritten afterwards, so the final bytes are unchanged."""
    n = mm.shape[0]
    step = max(1, block_bytes // max(1, mm[0].nbytes))
    for a in range(0, n, step):
        mm[a:a + step] = 0
        mm.flush()


def remove_stale(tmp):
    """Remove a leftover temp file of a killed run, so it is not counted against (or mistaken for) free space."""
    if os.path.exists(tmp):
        os.remove(tmp)


def preflight(run, path, n_mols, tmp, lg=None):
    """Disk check before the model is loaded, from the snapshot's config.json. Exits if the float16 array cannot fit; warns up front if a float32
    retry (only reachable on a float16 overflow) would not fit."""
    with open(os.path.join(path, "config.json")) as f:
        cfg = json.load(f)
    shape_elems = n_mols * (int(cfg["num_hidden_layers"]) + 1) * int(cfg["hidden_size"])
    remove_stale(tmp)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(tmp))).free
    need16, need32 = shape_elems * 2, shape_elems * 4
    if not disk_ok(need16, free):
        sys.exit(f"{run}: not enough free disk for the float16 features: need {need16} bytes (plus 10% and a 2 GiB reserve), free {free} bytes; nothing was loaded")
    if not disk_ok(need32, free) and lg:
        lg.warning(f"{run}: free disk ({free} bytes) would not fit a float32 retry ({need32} bytes plus reserve); a float16 overflow would abort the run")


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


def extract_names(model, tok, names, lg=None, out=None):
    """Pooled name-span hidden states, upcast to float32 before the span mean. Returns (out, span token counts, per-layer max|value|).
    `out` is a preallocated (N, n_layers+1, hidden) array (float16 or float32, e.g. an open_memmap); each molecule's row is written as it is
    computed, so the full float32 array is never held. With out=None a float32 array is allocated (small runs and tests).
    A float16 `out` raises OverflowError on the first row that is finite in float32 but not after the cast (nothing is silently clipped).
    A row that is not finite in float32 raises RuntimeError at once (naming molecule and layer): a float32 retry cannot fix it."""
    import mlx.core as mx
    n_layers, H = model.args.num_hidden_layers, model.args.hidden_size
    L = n_layers + 1
    if out is None:
        out = np.zeros((len(names), L, H), np.float32)
    assert out.shape == (len(names), L, H), (out.shape, len(names), L, H)
    mxabs = np.zeros(L, np.float32)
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
        row = np.array(pooled)
        st = row_status(row)
        if st == "nonfinite_input":
            bad = int(np.where(~np.isfinite(row).all(axis=1))[0][0])
            raise RuntimeError(f"molecule {j} ({name!r}): non-finite hidden state in float32 at layer {bad}; not retrying")
        if st == "fp16_overflow" and out.dtype == np.float16:
            raise OverflowError(f"{name!r} (row {j}): non-finite after cast to {out.dtype}")
        out[j] = row.astype(out.dtype)
        mxabs = np.maximum(mxabs, np.abs(row).max(axis=1))
        nsel.append(len(sel))
        if lg and (j < 5 or j % 1000 == 0):
            lg.info(f"{j}/{len(names)} {time.time()-t0:.0f}s span={tok.decode([enc['input_ids'][i] for i in sel])!r}")
    return out, nsel, [float(x) for x in mxabs]


def extract_to_file(model, tok, names, nl, H, tmp, lg, run, post=None):
    """Extract into an on-disk float16 array at `tmp` (peak RAM is the model plus a few MB). If a row overflows float16 the float16 file is dropped
    and removed, and the whole extraction is repeated into a float32 array. Returns (out, nsel, max_abs, stored dtype name). Each allocation is
    preceded by a free-disk check and preallocated on disk. `post(out)`, if given, runs on the finished array inside the cleanup (e.g. sanity
    checks), so its failure also removes the temp file. Any failure removes the partial temp file."""
    def alloc(dtype):
        remove_stale(tmp)
        need = len(names) * nl * H * np.dtype(dtype).itemsize
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(tmp))).free
        if not disk_ok(need, free):
            sys.exit(f"{run}: not enough free disk for the {np.dtype(dtype).name} features: need {need} bytes (plus 10% and a 2 GiB reserve), free {free} bytes")
        mm = np.lib.format.open_memmap(guard_write(tmp), mode="w+", dtype=dtype, shape=(len(names), nl, H))
        prealloc(mm)
        return mm
    out = None
    try:
        retry, res, stored = None, None, None
        try:
            out = alloc(np.float16)
            res, stored = extract_names(model, tok, names, lg, out=out), "float16"
        except OverflowError as e:
            retry = str(e)            # only record it here: inside this block the exception traceback keeps the float16 memmap alive
        if retry is not None:
            if lg:
                lg.info(f"{run}: fp16 overflow ({retry}), repeating the extraction into float32")
            out = None                # the memmap is now unreferenced, so unlinking the file really frees its blocks
            os.remove(tmp)
            out = alloc(np.float32)
            res, stored = extract_names(model, tok, names, lg, out=out), "float32"
        if post is not None:
            post(out)
        return (*res, stored)
    except BaseException:
        out = None
        if os.path.exists(tmp):
            os.remove(tmp)            # never leave a partial multi-GB temp file behind
        raise


def tokenizer_mismatches(ref_tok, tok, names):
    """Indices of prompts where input_ids or the name-span token indices (from offsets) differ between two tokenizers."""
    bad = []
    for i, n in enumerate(names):
        text = PREFIX + n + SUFFIX
        a, b = len(PREFIX), len(PREFIX) + len(n)
        x, y = ref_tok(text, return_offsets_mapping=True), tok(text, return_offsets_mapping=True)
        sx = name_span([tuple(o) for o in x["offset_mapping"]], a, b)
        sy = name_span([tuple(o) for o in y["offset_mapping"]], a, b)
        if x["input_ids"] != y["input_ids"] or sx != sy:
            bad.append(i)
    return bad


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
    cache_limit = None
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(CACHE_LIMIT)
        cache_limit = CACHE_LIMIT
    for run in argv:
        if run not in RUNS:
            sys.exit(f"unknown run {run}")
        if RUNS[run]["backend"] != "mlx":
            sys.exit(f"{run}: backend {RUNS[run]['backend']} is not handled by the MLX extractor")
    m = load_mols().set_index("mol_id")
    ids = variant_ids(load_mols(), "named")
    names = [m.loc[i, "prompt_name"] for i in ids]
    todo = []
    for run in argv:
        npy, idp, metap = feat_paths(run)
        if all(os.path.exists(p) for p in (npy, idp, metap)):
            lg.info(f"{run}: exists, skipping"); continue
        if os.path.exists(npy):
            sys.exit(f"{run}: {npy} exists without mol_ids/meta (a pre-stage-2 file); refusing to overwrite")
        todo.append(run)
    # tokenizer gate: ids and name-span indices must equal the 1.5B HF tokenizer's for every prompt, before any model is loaded
    toks = {}
    if todo:
        hf = AutoTokenizer.from_pretrained(snap_path(*HF15), trust_remote_code=False)
        for run in todo:
            r = RUNS[run]
            toks[run] = AutoTokenizer.from_pretrained(snap_path(r["repo"], r["rev"]), trust_remote_code=False)
            bad = tokenizer_mismatches(hf, toks[run], names)
            if bad:
                sys.exit(f"{run}: tokenizer differs from Qwen/Qwen2.5-1.5B (ids or name span) on {len(bad)} prompts, first {bad[:5]}; refusing to run")
            lg.info(f"{run}: tokenizer gate passed ({len(names)} prompts)")
    for run in todo:
        npy, idp, metap = feat_paths(run)
        r = RUNS[run]
        path = snap_path(r["repo"], r["rev"])
        tmp = npy + ".tmp.npy"
        preflight(run, path, len(names), tmp, lg)
        model = load_mlx(path)
        tok = toks[run]
        act = str(model.model.embed_tokens.scales.dtype) if hasattr(model.model.embed_tokens, "scales") else str(model.model.embed_tokens.weight.dtype)
        lg.info(f"{run}: loaded {r['repo']}@{r['rev']} dtype {r['dtype']} init {r['init']} activation dtype {act}")
        t0 = time.time()
        nl, H = int(model.args.num_hidden_layers) + 1, int(model.args.hidden_size)
        # rows are written straight into an on-disk float16 array (peak RAM is the model plus a few MB). If any row overflows float16
        # the whole extraction is repeated into a float32 array (second pass; same as the old all-or-nothing fp32 fallback).
        sanity_box = []

        def post(arr):
            sanity_box.append(sanity_tokens(model, tok))
            arr.flush()
            # finite check, one layer at a time (never a full-size temporary)
            assert all(np.isfinite(arr[:, l]).all() for l in range(nl))
        out, nsel, mx_, stored = extract_to_file(model, tok, names, nl, H, tmp, lg, run, post=post)
        wall = time.time() - t0
        sanity = sanity_box[0]
        meta = dict(run=run, repo=r["repo"], rev=r["rev"], dtype=r["dtype"], init=r["init"],
                    n_layers=int(model.args.num_hidden_layers), hidden=int(model.args.hidden_size), stored_dtype=stored,
                    max_abs_per_layer=mx_, span_tokens_mean=float(np.mean(nsel)), span_tokens_max=int(max(nsel)),
                    wall_s=wall, sanity_next_tokens=sanity, mlx_version=mx.__version__ if hasattr(mx, "__version__") else None,
                    mlx_lm_version=mlx_lm.__version__, activation_dtype=act, mlx_cache_limit_bytes=cache_limit)
        lg.info(f"RUNSTAT {run}: n={len(ids)} shape={(len(names), nl, H)} stored={stored} max={max(mx_):.2f} span mean={np.mean(nsel):.2f} wall={wall:.0f}s sanity={sanity}")
        del out
        np.save(guard_write(idp), ids)
        with open(guard_write(metap), "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(tmp, npy)
        del model
        mx.clear_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
