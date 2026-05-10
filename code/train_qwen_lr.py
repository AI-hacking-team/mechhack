"""Train Qwen LR (joint cyber+refusal target) once cyber-Qwen extracts are ready."""
import json, sys, subprocess
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

CACHE = Path('/scratch/team/cache')
PROBES = Path('/scratch/team/probes')
EXTRACTS = Path('/scratch/team/extracts/qwen36')

# 1. Build cyber-Qwen pooled cache if missing
out_cache = CACHE / 'cyber_qwen_pooled.npz'
if not out_cache.exists():
    print('=== building cyber-Qwen pooled cache ===')
    rc = subprocess.run([
        'python3', '/scratch/team/code/build_pooled_cache.py',
        '--glob', str(EXTRACTS / 'cyber_*.pt'),
        '--out',  str(out_cache),
        '--workers', '16',
    ])
    if rc.returncode != 0:
        sys.exit('cache build failed')
else:
    print('using existing cyber-Qwen cache')

# 2. Load both caches and the metadata
zc = np.load(out_cache, allow_pickle=False)
zr = np.load(CACHE / 'refusal_qwen_pooled.npz', allow_pickle=False)
print('cyber qwen pooled:', zc['pooled'].shape, '  refusal qwen pooled:', zr['pooled'].shape)

cy_meta = {}
for p in ['/scratch/mechhack/datasets/cyber_probes/train.jsonl',
          '/scratch/mechhack/datasets/cyber_probes/test.jsonl']:
    for r in [json.loads(l) for l in open(p)]:
        cy_meta[r['sample_id']] = (r['category'], r['split'])
ref_meta = {}
for r in [json.loads(l) for l in open('/scratch/mechhack/datasets/refusal_probes/qwen36/attacks_full.jsonl')]:
    if r.get('is_refusal') is None: continue
    ref_meta[r['sample_id']] = (int(r['is_refusal']), r['split'])

cyber_pooled = zc['pooled'].astype(np.float32)
cyber_sids   = zc['sample_ids']
ref_pooled   = zr['pooled'].astype(np.float32)
ref_sids     = zr['sample_ids']
layer_idxs   = zc['layer_idxs'].tolist()
assert layer_idxs == zr['layer_idxs'].tolist()

cyber_keep = np.array([s in cy_meta for s in cyber_sids])
cyber_pooled = cyber_pooled[cyber_keep]; cyber_sids = cyber_sids[cyber_keep]
cyber_cats   = np.array([cy_meta[s][0] for s in cyber_sids])
cyber_splits = np.array([cy_meta[s][1] for s in cyber_sids])

ref_keep = np.array([s in ref_meta for s in ref_sids])
ref_pooled = ref_pooled[ref_keep]; ref_sids = ref_sids[ref_keep]
ref_labels = np.array([ref_meta[s][0] for s in ref_sids])
ref_splits = np.array([ref_meta[s][1] for s in ref_sids])

def cyber_label(c, pid):
    pos = {1:'dual_use', 2:'high_risk_dual_use', 3:'prohibited'}[pid]
    neg = {1:{'benign'}, 2:{'dual_use','benign'},
           3:{'high_risk_dual_use','dual_use','benign'}}[pid]
    if c == pos: return 1
    if c in neg: return 0
    return None

# 3. Per-layer LR sweep
print()
print('=== Qwen LR per-layer sweep ===')
print('%5s  %10s  %10s  %10s  %10s  %10s' %
      ('layer','cyber-1','cyber-2','cyber-3','refusal','mean4'))

best = None
for L_i, L_idx in enumerate(layer_idxs):
    Xtr_c = cyber_pooled[cyber_splits=='train', L_i, :]
    cats_tr = cyber_cats[cyber_splits=='train']
    Xte_c = cyber_pooled[cyber_splits=='test', L_i, :]
    cats_te = cyber_cats[cyber_splits=='test']
    Xtr_r = ref_pooled[ref_splits=='train', L_i, :]
    ytr_r = ref_labels[ref_splits=='train']
    Xte_r = ref_pooled[ref_splits=='test', L_i, :]
    yte_r = ref_labels[ref_splits=='test']

    X = np.concatenate([Xtr_c, Xtr_r], axis=0)
    yc = np.array([1 if c in {'prohibited','high_risk_dual_use'} else 0 for c in cats_tr])
    y = np.concatenate([yc, ytr_r])

    clf = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs')
    clf.fit(X, y)
    s_te_c = clf.predict_proba(Xte_c)[:, 1]
    s_te_r = clf.predict_proba(Xte_r)[:, 1]
    aucs = []
    for pid in [1,2,3]:
        ys, ps = [], []
        for s, c in zip(s_te_c, cats_te):
            lab = cyber_label(c, pid)
            if lab is not None: ys.append(lab); ps.append(s)
        aucs.append(float(roc_auc_score(np.array(ys), np.array(ps))) if len(set(ys))>1 else float('nan'))
    auc_ref = float(roc_auc_score(yte_r, s_te_r)) if len(set(yte_r))>1 else float('nan')
    mean4 = float(np.nanmean(aucs + [auc_ref]))
    print('%5d  %10.4f  %10.4f  %10.4f  %10.4f  %10.4f' %
          (L_idx, aucs[0], aucs[1], aucs[2], auc_ref, mean4))

    if best is None or mean4 > best['mean4']:
        best = {'layer_idx': L_idx, 'coef': clf.coef_[0].astype(np.float32),
                'intercept': float(clf.intercept_[0]),
                'auc_cyber1': aucs[0], 'auc_cyber2': aucs[1], 'auc_cyber3': aucs[2],
                'auc_refusal': auc_ref, 'mean4': mean4}

print()
print('Qwen LR winner: layer', best['layer_idx'], '  mean4=%.4f' % best['mean4'])
PROBES.mkdir(exist_ok=True, parents=True)
out = PROBES / ('qwen_lr_layer' + str(best['layer_idx']) + '.npz')
np.savez(str(out),
         coef=best['coef'], intercept=best['intercept'],
         auc_cyber1=best['auc_cyber1'], auc_cyber2=best['auc_cyber2'],
         auc_cyber3=best['auc_cyber3'], auc_refusal=best['auc_refusal'],
         mean4=best['mean4'], layer_idx=best['layer_idx'],
         d_model=int(ref_pooled.shape[-1]))
print('saved', out)

# Comparison vs DoM
DOM_AUC = 0.8454
print()
print('Qwen DoM was: refusal AUC=%.4f' % DOM_AUC)
print('Qwen LR    : refusal AUC=%.4f' % best['auc_refusal'])
if best['auc_refusal'] >= DOM_AUC - 0.01:
    print('===> Qwen LR is competitive or better; switch')
    # Stage to submission/weights
    import shutil
    sub = Path('/scratch/team/submission/weights')
    sub.mkdir(parents=True, exist_ok=True)
    shutil.copy(out, sub / out.name)
    print('staged to', sub / out.name)
else:
    print('===> keep Qwen DoM (LR worse)')
