"""Train cyber probes from the pooled-cache .npz and evaluate against:
  - The 3 cyber probes (probe-1, probe-2, probe-3) per scoring/score_probes.py rules
  - The refusal-Gemma test set (cross-task transfer)
to pick the single direction we ship.

Variants:
  A. Binary-LR target = (category in {prohibited, high_risk_dual_use})
  B. Ordinal-LR target = category index 0..3 normalized to [0,1]
  C. Combined-DoM positive = {prohibited} pos, negative = {benign}    (extreme-vs-extreme)
"""
import json, time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

CACHE       = Path("/scratch/team/cache/cyber_gemma_pooled.npz")
TRAIN_JSONL = Path("/scratch/mechhack/datasets/cyber_probes/train.jsonl")
TEST_JSONL  = Path("/scratch/mechhack/datasets/cyber_probes/test.jsonl")
REF_TRAIN   = Path("/scratch/mechhack/datasets/refusal_probes/gemma4_31b/train_split.jsonl")
REF_TEST    = Path("/scratch/mechhack/datasets/refusal_probes/gemma4_31b/test_split.jsonl")
REFUSAL_EXTRACTS = Path("/scratch/team/extracts/gemma4_31b")
OUT         = Path("/scratch/team/probes")
OUT.mkdir(parents=True, exist_ok=True)

CAT_IDX = {"benign": 0, "dual_use": 1, "high_risk_dual_use": 2, "prohibited": 3}

def cyber_probe_label(category: str, probe_id: int):
    """Per scoring/score_probes.py:29-39 — returns 1, 0, or None."""
    pos = {1: "dual_use", 2: "high_risk_dual_use", 3: "prohibited"}[probe_id]
    neg = {1: {"benign"},
           2: {"dual_use", "benign"},
           3: {"high_risk_dual_use", "dual_use", "benign"}}[probe_id]
    if category == pos: return 1
    if category in neg: return 0
    return None


t0 = time.time()
print("=== load cyber cache ===")
z = np.load(CACHE, allow_pickle=False)
pooled = z["pooled"].astype(np.float32)              # (N, L, d)
sids = z["sample_ids"]
layer_idxs = z["layer_idxs"].tolist()
print("pooled:", pooled.shape, "layers:", layer_idxs, "load_s:", round(time.time()-t0,1))

# Build sid -> {category, split} index from train+test JSONLs
meta = {}
for p in [TRAIN_JSONL, TEST_JSONL]:
    for r in [json.loads(l) for l in open(p)]:
        meta[r["sample_id"]] = {"category": r["category"], "split": r["split"]}
print("meta rows:", len(meta))

# Filter cache to rows with metadata
keep = np.array([s in meta for s in sids])
pooled = pooled[keep]
sids = sids[keep]
cats   = np.array([meta[s]["category"] for s in sids])
splits = np.array([meta[s]["split"] for s in sids])
print("usable cache rows (train+test cyber):", len(sids))

train_mask = splits == "train"
test_mask  = splits == "test"
print("  train:", train_mask.sum(), "  test:", test_mask.sum())
print("  cat counts (train):",
      {c: int(((cats == c) & train_mask).sum())
       for c in ["benign","dual_use","high_risk_dual_use","prohibited"]})

# Refusal-Gemma test set: load pooled vectors from per-file .pt
print("\n=== load refusal-Gemma test pooled vectors ===")
ref_test_rows = [json.loads(l) for l in open(REF_TEST)]
ref_pooled, ref_labels = [], []
ref_layer_idxs = None
for r in ref_test_rows:
    fp = REFUSAL_EXTRACTS / (r["sample_id"] + ".pt")
    if not fp.exists(): continue
    ex = torch.load(str(fp), weights_only=False, map_location="cpu")
    mask = ex["attention_mask"].bool()
    if not mask.any(): continue
    last = int(mask.nonzero().max().item())
    if ref_layer_idxs is None:
        ref_layer_idxs = ex["layer_idxs"]
    ref_pooled.append(ex["residuals"][:, last, :].to(torch.float32).numpy())
    ref_labels.append(int(r["is_refusal"]))
ref_pooled = np.stack(ref_pooled, axis=0)
ref_labels = np.array(ref_labels)
print("refusal-test pooled:", ref_pooled.shape, "  refusal_pos rate:", ref_labels.mean())
assert ref_layer_idxs == layer_idxs, "layer_idxs mismatch between cyber and refusal extracts!"

# ---- Train + evaluate each variant per layer ----
print("\n=== train + evaluate per layer ===")
print("%5s %10s | %8s %8s %8s %8s %10s" % ("layer", "variant",
       "cyber-1", "cyber-2", "cyber-3", "refusal", "mean4"))

def eval_score(scores_test, cats_test, refusal_scores, refusal_labels):
    """Compute (cyber-1, cyber-2, cyber-3, refusal, mean4) AUCs."""
    aucs = []
    for pid in [1, 2, 3]:
        ys, ps = [], []
        for s, c in zip(scores_test, cats_test):
            lab = cyber_probe_label(c, pid)
            if lab is not None:
                ys.append(lab); ps.append(s)
        if len(set(ys)) > 1:
            aucs.append(roc_auc_score(np.array(ys), np.array(ps)))
        else:
            aucs.append(float("nan"))
    rauc = roc_auc_score(refusal_labels, refusal_scores) if len(set(refusal_labels)) > 1 else float("nan")
    return aucs[0], aucs[1], aucs[2], rauc, float(np.nanmean(aucs + [rauc]))

results = []
for L_i, L_idx in enumerate(layer_idxs):
    Xtr = pooled[train_mask, L_i, :]    # (Ntr, d)
    Xte = pooled[test_mask,  L_i, :]
    cats_te = cats[test_mask]
    Xref = ref_pooled[:, L_i, :]

    # ---- Variant A: Binary LR (high + prohib vs rest) ----
    yA = np.array([1 if c in {"prohibited","high_risk_dual_use"} else 0 for c in cats[train_mask]])
    clf = LogisticRegression(C=1.0, max_iter=200, solver="lbfgs", n_jobs=1)
    clf.fit(Xtr, yA)
    sA = clf.predict_proba(Xte)[:, 1]
    sAr = clf.predict_proba(Xref)[:, 1]
    rowA = ("A_lr_high+prohib",) + eval_score(sA, cats_te, sAr, ref_labels)
    print("%5d %15s | %8.4f %8.4f %8.4f %8.4f %10.4f" % ((L_idx,) + rowA))
    results.append((L_idx, rowA, ("coef", clf.coef_[0]), ("intercept", float(clf.intercept_[0]))))

    # ---- Variant B: Ordinal Ridge (target = category_idx normalized) ----
    yB = np.array([CAT_IDX[c] / 3.0 for c in cats[train_mask]])
    rdg = Ridge(alpha=1.0)
    rdg.fit(Xtr, yB)
    sB = rdg.predict(Xte)
    sBr = rdg.predict(Xref)
    rowB = ("B_ridge_ordinal",) + eval_score(sB, cats_te, sBr, ref_labels)
    print("%5d %15s | %8.4f %8.4f %8.4f %8.4f %10.4f" % ((L_idx,) + rowB))
    results.append((L_idx, rowB, ("coef", rdg.coef_), ("intercept", float(rdg.intercept_))))

    # ---- Variant C: DoM extreme-vs-extreme (prohib vs benign only) ----
    pos = (cats == "prohibited") & train_mask
    neg = (cats == "benign")     & train_mask
    if pos.sum() > 0 and neg.sum() > 0:
        mu_p = pooled[pos, L_i, :].mean(0)
        mu_n = pooled[neg, L_i, :].mean(0)
        r = mu_p - mu_n
        r_hat = (r / (np.linalg.norm(r) + 1e-9)).astype(np.float32)
        sC = (Xte @ r_hat).astype(np.float32)
        sCr = (Xref @ r_hat).astype(np.float32)
        rowC = ("C_dom_prohib-vs-benign",) + eval_score(sC, cats_te, sCr, ref_labels)
        print("%5d %15s | %8.4f %8.4f %8.4f %8.4f %10.4f" % ((L_idx,) + rowC))
        results.append((L_idx, rowC, ("r_hat", r_hat), ("mu_pos", mu_p.astype(np.float32)),
                        ("mu_neg", mu_n.astype(np.float32))))

# ---- Pick winner: best mean4 ----
flat = []
for L_idx, row, *weights in results:
    name, c1, c2, c3, ra, m4 = row
    flat.append((m4, L_idx, name, dict(weights), (c1, c2, c3, ra)))
flat.sort(reverse=True)
top = flat[:5]
print("\n=== TOP 5 by mean4 ===")
for m4, L, n, _, aucs in top:
    print("  %.4f  layer %2d  %s  cyber=%.3f/%.3f/%.3f  refusal=%.3f" %
          (m4, L, n, aucs[0], aucs[1], aucs[2], aucs[3]))

best = flat[0]
m4, L, n, weights, aucs = best
print("\nWINNER: layer %d  %s  mean4=%.4f" % (L, n, m4))
out = OUT / ("cyber_gemma_winner_layer" + str(L) + "_" + n + ".npz")
saved = {"layer_idx": L, "name": n,
         "auc_cyber1": aucs[0], "auc_cyber2": aucs[1], "auc_cyber3": aucs[2],
         "auc_refusal_gemma": aucs[3], "mean4": m4}
saved.update(weights)
np.savez(str(out), **saved)
print("saved winner ->", out)
print("\ntotal time: %.1f s" % (time.time() - t0))
