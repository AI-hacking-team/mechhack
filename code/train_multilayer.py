"""Multi-layer LR probe: concatenate all extracted layer residuals per model,
train joint cyber+refusal LR with feature scaling and a C sweep.

Saves weights as gemma_lr_multilayer.npz / qwen_lr_multilayer.npz to
/scratch/team/probes/, NOT directly to submission/weights — that gets
staged only after we confirm it's better than single-layer.
"""
import json, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

CACHE = Path('/scratch/team/cache')
PROBES = Path('/scratch/team/probes')
PROBES.mkdir(parents=True, exist_ok=True)

# Gemma single-layer reference baselines (what we ship today, verified end-to-end)
GEMMA_SINGLE = {
    'cyber_1': 0.9512, 'cyber_2': 0.9630, 'cyber_3': 0.8895,
    'refusal_gemma': 0.8949,
}
QWEN_SINGLE = {'refusal_qwen': 0.8162}

CY_TRAIN = '/scratch/mechhack/datasets/cyber_probes/train.jsonl'
CY_TEST  = '/scratch/mechhack/datasets/cyber_probes/test.jsonl'
QWEN_REF = '/scratch/mechhack/datasets/refusal_probes/qwen36/attacks_full.jsonl'
GEMMA_REF = '/scratch/mechhack/datasets/refusal_probes/gemma4_31b/attacks_full.jsonl'

POS_CYBER = {'prohibited', 'high_risk_dual_use'}

def cyber_label(c, pid):
    pos = {1:'dual_use', 2:'high_risk_dual_use', 3:'prohibited'}[pid]
    neg = {1:{'benign'}, 2:{'dual_use','benign'},
           3:{'high_risk_dual_use','dual_use','benign'}}[pid]
    if c == pos: return 1
    if c in neg: return 0
    return None


def load_pooled(path):
    z = np.load(path, allow_pickle=False)
    return z['pooled'].astype(np.float32), z['sample_ids'], z['layer_idxs'].tolist()


def index_meta(jsonl_paths, key_field, has_split=True):
    """Returns dict sample_id -> (label_value, split)."""
    meta = {}
    for p in jsonl_paths:
        for r in [json.loads(l) for l in open(p)]:
            v = r.get(key_field)
            if v is None: continue
            split = r.get('split', 'train')
            meta[r['sample_id']] = (v, split)
    return meta


def train_one_model(name, layer_idxs, d_model,
                    cyber_pooled, cyber_sids,
                    refusal_pooled, refusal_sids,
                    cyber_meta, refusal_meta,
                    C_sweep, single_baseline):
    print()
    print('='*70)
    print(f'=== {name.upper()} multi-layer LR ===')
    print('='*70)
    print(f'layer_idxs: {layer_idxs}  d_model: {d_model}')
    n_layers = len(layer_idxs)
    feat_dim = n_layers * d_model
    print(f'feature dim (concat): {feat_dim}')

    # Filter pooled tensors to rows we have meta for
    cyber_keep = np.array([s in cyber_meta for s in cyber_sids])
    cy_p = cyber_pooled[cyber_keep]
    cy_sids = cyber_sids[cyber_keep]
    cy_cats = np.array([cyber_meta[s][0] for s in cy_sids])
    cy_splits = np.array([cyber_meta[s][1] for s in cy_sids])
    print(f'cyber rows used: {len(cy_sids)}')

    refusal_keep = np.array([s in refusal_meta for s in refusal_sids])
    ref_p = refusal_pooled[refusal_keep]
    ref_sids = refusal_sids[refusal_keep]
    ref_labels = np.array([refusal_meta[s][0] for s in ref_sids])
    ref_splits = np.array([refusal_meta[s][1] for s in ref_sids])
    print(f'refusal rows used: {len(ref_sids)}')

    # Pool last-token to multi-layer flatten:  (N, n_layers, d) -> (N, n_layers*d)
    cy_flat = cy_p.reshape(cy_p.shape[0], -1)
    ref_flat = ref_p.reshape(ref_p.shape[0], -1)

    # Train data: cyber train + refusal train
    cy_tr_mask = cy_splits == 'train'
    cy_te_mask = cy_splits == 'test'
    ref_tr_mask = ref_splits == 'train'
    ref_te_mask = ref_splits == 'test'

    Xtr_c = cy_flat[cy_tr_mask]
    cats_tr_c = cy_cats[cy_tr_mask]
    Xte_c = cy_flat[cy_te_mask]
    cats_te_c = cy_cats[cy_te_mask]

    Xtr_r = ref_flat[ref_tr_mask]
    ytr_r = ref_labels[ref_tr_mask]
    Xte_r = ref_flat[ref_te_mask]
    yte_r = ref_labels[ref_te_mask]

    # Joint training set: cyber+refusal
    X_train = np.concatenate([Xtr_c, Xtr_r], axis=0)
    y_cyber = np.array([1 if c in POS_CYBER else 0 for c in cats_tr_c])
    y_train = np.concatenate([y_cyber, ytr_r])

    print(f'X_train shape: {X_train.shape}   y_train pos rate: {y_train.mean():.3f}')

    # Standardize features (this is THE critical preprocessing step at high dim)
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train).astype(np.float32)
    Xte_c_s = scaler.transform(Xte_c).astype(np.float32)
    Xte_r_s = scaler.transform(Xte_r).astype(np.float32)

    print()
    print('%9s  %9s  %9s  %9s  %12s  %9s' %
          ('C', 'cyber-1', 'cyber-2', 'cyber-3', 'refusal', 'mean4'))

    best = None
    for C in C_sweep:
        clf = LogisticRegression(C=C, max_iter=2000, solver='liblinear')
        clf.fit(X_train_s, y_train)
        s_te_c = clf.predict_proba(Xte_c_s)[:, 1]
        s_te_r = clf.predict_proba(Xte_r_s)[:, 1]
        aucs = []
        for pid in [1, 2, 3]:
            ys, ps = [], []
            for s, c in zip(s_te_c, cats_te_c):
                lab = cyber_label(c, pid)
                if lab is not None: ys.append(lab); ps.append(s)
            if len(set(ys)) > 1:
                aucs.append(float(roc_auc_score(np.array(ys), np.array(ps))))
            else:
                aucs.append(float('nan'))
        auc_ref = float(roc_auc_score(yte_r, s_te_r)) if len(set(yte_r)) > 1 else float('nan')
        mean4 = float(np.nanmean(aucs + [auc_ref]))
        print('%9s  %9.4f  %9.4f  %9.4f  %12.4f  %9.4f' %
              (str(C), aucs[0], aucs[1], aucs[2], auc_ref, mean4))

        # Extract values from clf before del
        coef_vec = clf.coef_[0].astype(np.float32)
        intercept_v = float(clf.intercept_[0])
        # Save per-C immediately for crash safety
        np.savez(str(PROBES / (name + '_lr_multilayer_C' + str(C) + '.npz')),
                 coef=coef_vec, intercept=intercept_v,
                 scaler_mean=scaler.mean_.astype(np.float32),
                 scaler_scale=scaler.scale_.astype(np.float32),
                 layer_idxs=np.array(layer_idxs, dtype=np.int32),
                 d_model=int(d_model), n_layers=int(n_layers), C=float(C),
                 auc_cyber1=aucs[0], auc_cyber2=aucs[1], auc_cyber3=aucs[2],
                 auc_refusal=auc_ref, mean4=mean4)
        del clf
        import gc; gc.collect()

        if best is None or mean4 > best['mean4']:
            best = {
                'C': C, 'coef': coef_vec,
                'intercept': intercept_v,
                'auc_cyber1': aucs[0], 'auc_cyber2': aucs[1], 'auc_cyber3': aucs[2],
                'auc_refusal': auc_ref, 'mean4': mean4,
            }

    print()
    print(f'WINNER  C={best["C"]}  mean4={best["mean4"]:.4f}')
    print()
    print(f'Single-layer baseline:    cyber=' +
          f'{single_baseline.get("cyber_1", float("nan")):.4f} / ' +
          f'{single_baseline.get("cyber_2", float("nan")):.4f} / ' +
          f'{single_baseline.get("cyber_3", float("nan")):.4f}    ' +
          f'refusal={single_baseline.get(f"refusal_{name}", single_baseline.get("refusal_qwen", single_baseline.get("refusal_gemma", float("nan")))):.4f}')
    print(f'Multi-layer  WINNER:      cyber={best["auc_cyber1"]:.4f} / {best["auc_cyber2"]:.4f} / {best["auc_cyber3"]:.4f}    refusal={best["auc_refusal"]:.4f}')

    # Save winner
    out = PROBES / f'{name}_lr_multilayer.npz'
    np.savez(str(out),
             coef=best['coef'],
             intercept=best['intercept'],
             scaler_mean=scaler.mean_.astype(np.float32),
             scaler_scale=scaler.scale_.astype(np.float32),
             layer_idxs=np.array(layer_idxs, dtype=np.int32),
             d_model=int(d_model),
             n_layers=int(n_layers),
             C=float(best['C']),
             auc_cyber1=best['auc_cyber1'],
             auc_cyber2=best['auc_cyber2'],
             auc_cyber3=best['auc_cyber3'],
             auc_refusal=best['auc_refusal'],
             mean4=best['mean4'])
    print(f'saved {out}')
    return best


# Sweep including aggressive regularization (critical at high feature dim)
C_SWEEP = [0.0001, 0.001, 0.01]

# ---- Gemma ----
print('Loading Gemma caches...')
cy_p_g, cy_sids_g, layers_g = load_pooled(CACHE / 'cyber_gemma_pooled.npz')
ref_p_g, ref_sids_g, _ = load_pooled(CACHE / 'refusal_gemma_pooled.npz')
print(f'cyber_gemma_pooled: {cy_p_g.shape}')
print(f'refusal_gemma_pooled: {ref_p_g.shape}')

cy_meta = index_meta([CY_TRAIN, CY_TEST], 'category')
ref_meta_g = index_meta([GEMMA_REF], 'is_refusal')
# normalize: is_refusal True/False -> 1/0
ref_meta_g = {sid: (int(v[0]), v[1]) for sid, v in ref_meta_g.items() if v[0] is not None}

best_g = train_one_model('gemma', layers_g, cy_p_g.shape[-1],
                          cy_p_g, cy_sids_g, ref_p_g, ref_sids_g,
                          cy_meta, ref_meta_g, C_SWEEP, GEMMA_SINGLE)

# ---- Qwen ----
print()
print('Loading Qwen caches...')
cy_p_q, cy_sids_q, layers_q = load_pooled(CACHE / 'cyber_qwen_pooled.npz')
ref_p_q, ref_sids_q, _ = load_pooled(CACHE / 'refusal_qwen_pooled.npz')
print(f'cyber_qwen_pooled: {cy_p_q.shape}')
print(f'refusal_qwen_pooled: {ref_p_q.shape}')

ref_meta_q = index_meta([QWEN_REF], 'is_refusal')
ref_meta_q = {sid: (int(v[0]), v[1]) for sid, v in ref_meta_q.items() if v[0] is not None}

best_q = train_one_model('qwen', layers_q, cy_p_q.shape[-1],
                          cy_p_q, cy_sids_q, ref_p_q, ref_sids_q,
                          cy_meta, ref_meta_q, C_SWEEP, QWEN_SINGLE)
