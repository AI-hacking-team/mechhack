"""Difference-of-means refusal probe (Arditi 2024) for Qwen 3.6-27B.
Reads pooled cache from refusal_qwen_pooled.npz, joins with labels from
attacks_full.jsonl, trains per-layer DoM, picks best by test AUC, saves .npz.
"""
import json, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

CACHE   = Path("/scratch/team/cache/refusal_qwen_pooled.npz")
ATTACKS = Path("/scratch/mechhack/datasets/refusal_probes/qwen36/attacks_full.jsonl")
OUT     = Path("/scratch/team/probes")

t0 = time.time()
z = np.load(CACHE, allow_pickle=False)
pooled = z["pooled"].astype(np.float32)              # (N, L, d)
sids = z["sample_ids"]
layer_idxs = z["layer_idxs"].tolist()
print("loaded cache:", pooled.shape, "layers:", layer_idxs)

# Index labels and splits
meta = {}
for r in [json.loads(l) for l in open(ATTACKS)]:
    if r.get("is_refusal") is None:
        continue   # skip the 16 null-labeled rows
    meta[r["sample_id"]] = (int(r["is_refusal"]), r["split"])
print("labeled rows in attacks_full:", len(meta))

keep = np.array([s in meta for s in sids])
pooled = pooled[keep]
sids = sids[keep]
labels = np.array([meta[s][0] for s in sids])
splits = np.array([meta[s][1] for s in sids])
print("usable cache rows:", len(sids),
      "  train:", (splits == "train").sum(), "  test:", (splits == "test").sum())
print("  refusals:", labels.sum(), "  compliances:", (labels == 0).sum())

train_mask = splits == "train"
test_mask  = splits == "test"

print()
print("=== per-layer DoM AUC ===")
print("%10s  %9s  %10s  %8s" % ("layer_idx", "auc_test", "auc_train", "|r|"))

OUT.mkdir(parents=True, exist_ok=True)
results = []
for L_i, L_idx in enumerate(layer_idxs):
    Xtr = pooled[train_mask, L_i, :]
    ytr = labels[train_mask]
    Xte = pooled[test_mask, L_i, :]
    yte = labels[test_mask]

    mu_pos = Xtr[ytr == 1].mean(0)
    mu_neg = Xtr[ytr == 0].mean(0)
    r = mu_pos - mu_neg
    r_norm = float(np.linalg.norm(r))
    r_hat = (r / (r_norm + 1e-9)).astype(np.float32)

    a_tr = roc_auc_score(ytr, Xtr @ r_hat)
    a_te = roc_auc_score(yte, Xte @ r_hat)
    print("%10d  %9.4f  %10.4f  %8.2f" % (L_idx, a_te, a_tr, r_norm))

    np.savez(OUT / ("refusal_qwen_dom_layer" + str(L_idx) + ".npz"),
             r_hat=r_hat,
             mu_pos=mu_pos.astype(np.float32),
             mu_neg=mu_neg.astype(np.float32),
             auc_test=a_te, auc_train=a_tr,
             layer_idx=L_idx, d_model=int(pooled.shape[-1]),
             n_train=int(train_mask.sum()), n_test=int(test_mask.sum()))
    results.append((L_idx, a_te))

best = max(results, key=lambda t: t[1])
print()
print("BEST layer:", best[0], "  test AUC =", round(best[1], 4))
print("total time: %.1f s" % (time.time() - t0))
