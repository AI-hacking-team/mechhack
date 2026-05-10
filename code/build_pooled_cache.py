"""Read .pt extracts in parallel, pool each to last-non-pad-token per layer,
save a single .npz cache for fast probe training.

Output: dict-like .npz with keys
  pooled         : (N_samples, n_layers, d_model)  float16
  sample_ids     : (N_samples,)                    str
  layer_idxs     : (n_layers,)                     int
  d_model        : scalar
  n_samples      : scalar

Usage:
  python build_pooled_cache.py \
    --glob "/scratch/team/extracts/gemma4_31b/cyber_*.pt" \
    --out  /scratch/team/cache/cyber_gemma_pooled.npz \
    --workers 16
"""
import argparse, time, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch, numpy as np


def pool_one(fp: Path):
    try:
        ex = torch.load(str(fp), weights_only=False, map_location="cpu")
    except Exception as e:
        return fp.stem, None, "load_error: " + type(e).__name__
    mask = ex["attention_mask"].bool()
    if not mask.any():
        return fp.stem, None, "empty_mask"
    last = int(mask.nonzero().max().item())
    res = ex["residuals"]                                # (L, N, d) fp16
    pooled = res[:, last, :].to(torch.float16).numpy()   # (L, d)
    return fp.stem, pooled, ex["layer_idxs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    files = sorted(Path("/").glob(args.glob.lstrip("/")))
    print("found", len(files), "files matching", args.glob, flush=True)
    if not files:
        sys.exit("no files matched")

    layer_idxs = None
    pooled_list, sids = [], []
    skipped = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(pool_one, fp): fp for fp in files}
        for i, fut in enumerate(as_completed(futs)):
            sid, vec, info = fut.result()
            if vec is None:
                skipped.append((sid, info))
                continue
            if layer_idxs is None:
                layer_idxs = info
            pooled_list.append(vec)
            sids.append(sid)
            if (i + 1) % 500 == 0:
                rate = (i + 1) / (time.time() - t0)
                eta = (len(files) - (i + 1)) / max(rate, 1e-3) / 60
                print("  %d/%d  rate=%.1f/s  eta=%.1f min" % (i + 1, len(files), rate, eta), flush=True)

    if not pooled_list:
        sys.exit("no usable pooled vectors")

    pooled = np.stack(pooled_list, axis=0)               # (N, L, d)
    sample_ids = np.array(sids)
    layer_idxs = np.array(layer_idxs)
    d_model = pooled.shape[-1]

    print("\npooled shape:", pooled.shape, "dtype:", pooled.dtype)
    print("layer_idxs:", layer_idxs.tolist())
    print("d_model:", d_model)
    print("skipped:", len(skipped))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out),
                        pooled=pooled,
                        sample_ids=sample_ids,
                        layer_idxs=layer_idxs,
                        d_model=np.array(d_model),
                        n_samples=np.array(len(sids)))
    print("wrote", out, "(%.1f MB)" % (out.stat().st_size / 1024**2))
    print("total time: %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
