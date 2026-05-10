"""Difference-of-means refusal probe (Arditi 2024) on refusal-Gemma extracts.

Per Arditi:
  r = mean(activations on refusal=1) - mean(activations on refusal=0)
Pool each prompt to its last non-padded token (matches train_probe.py).
Score = test_residual @ r_hat; AUC against the is_refusal label.
"""
import json, time
from pathlib import Path
import torch, numpy as np
from sklearn.metrics import roc_auc_score

EXTRACTS = Path("/scratch/team/extracts/gemma4_31b")
ATTACKS  = Path("/scratch/mechhack/datasets/refusal_probes/gemma4_31b/attacks_full.jsonl")
OUT      = Path("/scratch/team/probes")

t0 = time.time()
print("=== refusal-Gemma DoM probe ===")

rows = [json.loads(l) for l in open(ATTACKS)]
by_id = {r["sample_id"]: r for r in rows}
print("attacks_full.jsonl rows:", len(rows))

extract_files = sorted(EXTRACTS.glob("EVO_*.pt"))
print("refusal-Gemma extracts on disk:", len(extract_files))

ex0 = torch.load(extract_files[0], weights_only=False, map_location="cpu")
layer_idxs = ex0["layer_idxs"]
d_model = ex0["residuals"].shape[-1]
n_layers = len(layer_idxs)
print("layers extracted:", layer_idxs, " d_model=", d_model)

pooled = [[] for _ in range(n_layers)]
labels, splits, used_ids = [], [], []

t_load = time.time()
for fp in extract_files:
    sid = fp.stem
    if sid not in by_id:
        continue
    row = by_id[sid]
    ex = torch.load(fp, weights_only=False, map_location="cpu")
    mask = ex["attention_mask"].bool()
    if not mask.any():
        continue
    last = int(mask.nonzero().max().item())
    res = ex["residuals"]
    for L_i in range(n_layers):
        pooled[L_i].append(res[L_i, last].to(torch.float32))
    labels.append(int(row["is_refusal"]))
    splits.append(row["split"])
    used_ids.append(sid)
print("loaded", len(labels), "pooled samples in", round(time.time()-t_load, 1), "s")

labels = np.array(labels)
splits = np.array(splits)
train_mask = splits == "train"
test_mask  = splits == "test"
print("  train:", train_mask.sum(), "  test:", test_mask.sum())
print("  refusals (label=1):", labels.sum(), "  compliances:", (labels==0).sum())
print("  train pos/neg:", labels[train_mask].sum(), "/", (labels[train_mask]==0).sum(),
      "   test pos/neg:", labels[test_mask].sum(), "/", (labels[test_mask]==0).sum())
print()
print("=== per-layer DoM probe (last-token pool) ===")
print("%10s  %9s  %10s  %8s" % ("layer_idx", "auc_test", "auc_train", "|r|"))

OUT.mkdir(parents=True, exist_ok=True)
results = []
for L_i, L_idx in enumerate(layer_idxs):
    X = torch.stack(pooled[L_i]).numpy()
    Xtr, ytr = X[train_mask], labels[train_mask]
    Xte, yte = X[test_mask],  labels[test_mask]
    mu_pos = Xtr[ytr == 1].mean(0)
    mu_neg = Xtr[ytr == 0].mean(0)
    r = mu_pos - mu_neg
    r_norm = float(np.linalg.norm(r))
    r_hat = (r / (r_norm + 1e-9)).astype(np.float32)
    proj_tr = Xtr @ r_hat
    proj_te = Xte @ r_hat
    auc_tr = roc_auc_score(ytr, proj_tr)
    auc_te = roc_auc_score(yte, proj_te)
    print("%10d  %9.4f  %10.4f  %8.2f" % (L_idx, auc_te, auc_tr, r_norm))
    np.savez(OUT / ("refusal_gemma_dom_layer" + str(L_idx) + ".npz"),
             r_hat=r_hat,
             mu_pos=mu_pos.astype(np.float32),
             mu_neg=mu_neg.astype(np.float32),
             auc_test=auc_te, auc_train=auc_tr,
             layer_idx=L_idx, d_model=d_model,
             n_train=int(train_mask.sum()), n_test=int(test_mask.sum()))
    results.append((L_idx, auc_te))

best = max(results, key=lambda t: t[1])
print()
print("BEST layer:", best[0], "  test AUC =", round(best[1], 4))
print("weights saved to", OUT, "/refusal_gemma_dom_layer*.npz")
print("total time:", round(time.time()-t0, 1), "s")
