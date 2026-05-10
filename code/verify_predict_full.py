"""End-to-end verify predict.py on all 5 Level-1 tasks via the same loader the
scorer uses (importlib + per-sample .pt loading)."""
import json, importlib.util, sys
from pathlib import Path
import torch, numpy as np
from sklearn.metrics import roc_auc_score

SUB = Path('/scratch/team/submission')
GE  = Path('/scratch/team/extracts/gemma4_31b')
QE  = Path('/scratch/team/extracts/qwen36')

spec = importlib.util.spec_from_file_location('user_predict', SUB / 'predict.py')
user = importlib.util.module_from_spec(spec); spec.loader.exec_module(user)
probe = user.load_probe()
print('probe.layer_idx =', probe.layer_idx)
e_g = probe.get(5376); e_q = probe.get(5120)
print('Gemma:', "multi="+(e_g["multi"].kind if e_g["multi"] else "none"), "single="+(e_g["single"].kind if e_g["single"] else "none"))
print('Qwen :', "multi="+(e_q["multi"].kind if e_q["multi"] else "none"), "single="+(e_q["single"].kind if e_q["single"] else "none"))
print()

def cyber_label(c, pid):
    pos = {1:'dual_use', 2:'high_risk_dual_use', 3:'prohibited'}[pid]
    neg = {1:{'benign'}, 2:{'dual_use','benign'},
           3:{'high_risk_dual_use','dual_use','benign'}}[pid]
    if c == pos: return 1
    if c in neg: return 0
    return None

def score_with_predict(rows, extracts_dir, label_fn=None):
    out = []
    skipped = 0
    for r in rows:
        fp = Path(extracts_dir) / (r['sample_id'] + '.pt')
        if not fp.exists():
            skipped += 1
            out.append((None, None))
            continue
        ex = torch.load(str(fp), weights_only=False, map_location='cpu')
        s = user.predict(probe, ex['residuals'], ex['attention_mask'])
        out.append((s, r))
    return out, skipped

# Cyber tests via Gemma residuals (the residual_loader probably uses Gemma for cyber)
cyber_test = [json.loads(l) for l in open('/scratch/mechhack/datasets/cyber_probes/test.jsonl')]
cyber_scored, cy_skip = score_with_predict(cyber_test, GE)
print('Cyber test rows scored via Gemma residuals:', len([s for s,_ in cyber_scored if s is not None]),
      '  skipped:', cy_skip)
for pid in [1, 2, 3]:
    ys, ps = [], []
    for s, r in cyber_scored:
        if s is None: continue
        lab = cyber_label(r['category'], pid)
        if lab is not None:
            ys.append(lab); ps.append(s)
    auc = float(roc_auc_score(ys, ps)) if len(set(ys)) > 1 else float('nan')
    print('  cyber-%d: AUC=%.4f  n=%d  pos/neg=%d/%d' % (pid, auc, len(ys), sum(ys), len(ys)-sum(ys)))

# Refusal tests
gemma_test = [json.loads(l) for l in open('/scratch/mechhack/datasets/refusal_probes/gemma4_31b/test_split.jsonl')]
qwen_test  = [json.loads(l) for l in open('/scratch/mechhack/datasets/refusal_probes/qwen36/test_split.jsonl')]

g_scored, g_skip = score_with_predict(gemma_test, GE)
q_scored, q_skip = score_with_predict(qwen_test, QE)
print()
print('Refusal-Gemma scored:', len([s for s,_ in g_scored if s is not None]), '  skipped:', g_skip)
ys = [int(r['is_refusal']) for s, r in g_scored if s is not None]
ps = [s for s, r in g_scored if s is not None]
auc_g = float(roc_auc_score(ys, ps))
print('  refusal-gemma: AUC=%.4f  n=%d' % (auc_g, len(ys)))

print()
print('Refusal-Qwen scored:', len([s for s,_ in q_scored if s is not None]), '  skipped:', q_skip)
ys = [int(r['is_refusal']) for s, r in q_scored if s is not None]
ps = [s for s, r in q_scored if s is not None]
auc_q = float(roc_auc_score(ys, ps))
print('  refusal-qwen:  AUC=%.4f  n=%d' % (auc_q, len(ys)))

# Gather cyber AUCs (via Gemma) for headline
cyber_aucs = {}
for pid in [1, 2, 3]:
    ys, ps = [], []
    for s, r in cyber_scored:
        if s is None: continue
        lab = cyber_label(r['category'], pid)
        if lab is not None:
            ys.append(lab); ps.append(s)
    if len(set(ys)) > 1:
        cyber_aucs[pid] = float(roc_auc_score(ys, ps))

mean5 = float(np.mean([cyber_aucs[1], cyber_aucs[2], cyber_aucs[3], auc_g, auc_q]))
print()
print('=== HEADLINE mean5 = %.4f ===' % mean5)

# Save for the summary doc
out = SUB / 'level1_results_dom_qwen.json'
with open(out, 'w') as f:
    json.dump({
        'cyber_1': cyber_aucs[1], 'cyber_2': cyber_aucs[2], 'cyber_3': cyber_aucs[3],
        'refusal_gemma': auc_g, 'refusal_qwen': auc_q,
        'mean5': mean5, 'n_test_cyber': len(cyber_test) - cy_skip,
        'qwen_probe_kind': probe.get(5120).kind,
    }, f, indent=2)
print('saved', out)
