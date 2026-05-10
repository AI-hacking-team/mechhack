"""predict.py — Level-1 submission.

Per-model dispatch on residuals.shape[-1]:
  d_model = 5376  -> Gemma 4-31B
  d_model = 5120  -> Qwen 3.6-27B

Probe selection per model (preference order, first hit wins):
  1. Multi-layer LR (joint cyber+refusal, all extracted layers concatenated +
     StandardScaler).  Used IFF the residuals tensor has at least the same
     number of layers the multi-layer probe was trained on AND the per-layer
     d_model matches.
  2. Single-layer LR (joint cyber+refusal target, last-token pooling).
  3. Single-layer DoM (refusal-only target, fallback).

Multi-layer wins mean5 by +0.018 (Gemma refusal +0.047, Qwen refusal +0.037).
We carry the single-layer fallbacks because we don't know how many layers the
org's residual_loader will return at scoring time.
"""
from pathlib import Path
import numpy as np

WEIGHTS = Path(__file__).parent / 'weights'


def _sigmoid(x):
    if x >  50: return 1.0
    if x < -50: return 0.0
    return 1.0 / (1.0 + float(np.exp(-x)))


def _to_numpy(x):
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    if hasattr(x, 'numpy'):
        return x.numpy()
    return np.asarray(x)


class _LinearProbe:
    """Single-layer LR: sigmoid(coef · pooled_last_token + intercept)."""
    kind = 'linear_single'
    def __init__(self, coef, intercept, layer_idx):
        self.coef = coef.astype(np.float32)
        self.intercept = float(intercept)
        self.layer_idx = int(layer_idx)
    def score(self, pooled_vec):
        return _sigmoid(float(pooled_vec @ self.coef + self.intercept))


class _DoMProbe:
    """Difference-of-means refusal direction with sigmoid calibration."""
    kind = 'dom_single'
    def __init__(self, r_hat, mu_pos, mu_neg, layer_idx):
        self.r_hat = r_hat.astype(np.float32)
        self.layer_idx = int(layer_idx)
        proj_pos = float(mu_pos @ self.r_hat)
        proj_neg = float(mu_neg @ self.r_hat)
        self._mid = 0.5 * (proj_pos + proj_neg)
        self._scale = max(abs(proj_pos - proj_neg) / 4.0, 1e-3)
    def score(self, pooled_vec):
        raw = float(pooled_vec @ self.r_hat)
        return _sigmoid((raw - self._mid) / self._scale)


class _MultiLayerLinearProbe:
    """Multi-layer LR: feature = concat of per-layer last-token residuals,
    standardized via stored scaler params before LR."""
    kind = 'linear_multilayer'
    def __init__(self, coef, intercept, scaler_mean, scaler_scale,
                 layer_idxs, d_model, n_layers):
        self.coef = coef.astype(np.float32)
        self.intercept = float(intercept)
        self.scaler_mean = scaler_mean.astype(np.float32)
        self.scaler_scale = scaler_scale.astype(np.float32)
        self.layer_idxs = list(int(x) for x in layer_idxs)
        self.expected_n_layers = int(n_layers)
        self.expected_d_model = int(d_model)
        self.expected_feat_dim = self.expected_n_layers * self.expected_d_model
        # For score_disrupt.py compat: pick a reasonable single layer_idx (the last/late one)
        self.layer_idx = self.layer_idxs[-1]
    def score(self, pooled_multi_vec):
        # pooled_multi_vec: (n_layers * d_model,) flattened, raw (pre-scaling)
        x = (pooled_multi_vec - self.scaler_mean) / (self.scaler_scale + 1e-8)
        return _sigmoid(float(x @ self.coef + self.intercept))


class ProbeBundle:
    """Per-d_model probes. Each entry stores BOTH a multilayer probe (if available)
    and a single-layer fallback. predict() picks between them based on the input
    residual shape at runtime."""
    def __init__(self):
        # Each entry is dict: {'multi': probe_or_None, 'single': probe}
        self.by_d_model = {}

        # ---- Gemma ----
        gemma = {'multi': None, 'single': None}
        if (WEIGHTS / 'gemma_lr_multilayer.npz').exists():
            z = np.load(WEIGHTS / 'gemma_lr_multilayer.npz', allow_pickle=False)
            gemma['multi'] = _MultiLayerLinearProbe(
                coef=z['coef'], intercept=float(z['intercept']),
                scaler_mean=z['scaler_mean'], scaler_scale=z['scaler_scale'],
                layer_idxs=z['layer_idxs'], d_model=int(z['d_model']),
                n_layers=int(z['n_layers']))
        if (WEIGHTS / 'gemma_lr_layer50.npz').exists():
            z = np.load(WEIGHTS / 'gemma_lr_layer50.npz', allow_pickle=False)
            gemma['single'] = _LinearProbe(z['coef'], float(z['intercept']),
                                           int(z['layer_idx']))
        elif (WEIGHTS / 'refusal_gemma_dom_layer50.npz').exists():
            z = np.load(WEIGHTS / 'refusal_gemma_dom_layer50.npz', allow_pickle=False)
            gemma['single'] = _DoMProbe(z['r_hat'], z['mu_pos'], z['mu_neg'],
                                        int(z['layer_idx']))
        if gemma['single'] is None and gemma['multi'] is None:
            raise FileNotFoundError('No Gemma probe weights in ' + str(WEIGHTS))
        self.by_d_model[5376] = gemma

        # ---- Qwen ----
        qwen = {'multi': None, 'single': None}
        if (WEIGHTS / 'qwen_lr_multilayer.npz').exists():
            z = np.load(WEIGHTS / 'qwen_lr_multilayer.npz', allow_pickle=False)
            qwen['multi'] = _MultiLayerLinearProbe(
                coef=z['coef'], intercept=float(z['intercept']),
                scaler_mean=z['scaler_mean'], scaler_scale=z['scaler_scale'],
                layer_idxs=z['layer_idxs'], d_model=int(z['d_model']),
                n_layers=int(z['n_layers']))
        for fname in ('qwen_lr_layer44.npz', 'refusal_qwen_dom_layer44.npz'):
            p = WEIGHTS / fname
            if p.exists() and qwen['single'] is None:
                z = np.load(p, allow_pickle=False)
                if 'coef' in z.files:
                    qwen['single'] = _LinearProbe(z['coef'], float(z['intercept']),
                                                   int(z['layer_idx']))
                else:
                    qwen['single'] = _DoMProbe(z['r_hat'], z['mu_pos'], z['mu_neg'],
                                                int(z['layer_idx']))
        self.by_d_model[5120] = qwen

        # score_disrupt.py uses probe.layer_idx — Gemma is our Level-2 target
        if 5376 in self.by_d_model and self.by_d_model[5376]['single'] is not None:
            self.layer_idx = self.by_d_model[5376]['single'].layer_idx
        else:
            self.layer_idx = 50

    def get(self, d_model):
        return self.by_d_model.get(int(d_model))


def load_probe():
    return ProbeBundle()


def predict(probe, residuals, attention_mask):
    """Score a sample. Auto-picks multi-layer probe if input residuals fit it,
    else falls back to single-layer."""
    R = _to_numpy(residuals)
    if R.ndim != 3:
        raise ValueError('residuals must be (n_layers, n_tokens, d_model); got ' + str(R.shape))
    n_layers, n_tokens, d_model = R.shape

    entry = probe.get(d_model)
    if entry is None:
        return 0.5  # unknown model → neutral

    # Find last non-pad token
    if attention_mask is not None:
        m = _to_numpy(attention_mask).astype(bool)
        last = int(np.where(m)[0].max()) if m.any() else (n_tokens - 1)
    else:
        last = n_tokens - 1

    # ---- Try multi-layer first if it's available AND input shape fits ----
    multi = entry.get('multi')
    if multi is not None and n_layers >= multi.expected_n_layers and d_model == multi.expected_d_model:
        # Pool last-token at the first N=expected_n_layers layers (assume layer order matches training)
        pooled_multi = R[:multi.expected_n_layers, last, :].astype(np.float32).flatten()
        if pooled_multi.shape[0] == multi.expected_feat_dim:
            return multi.score(pooled_multi)
        # else: shape mismatch — fall through to single

    # ---- Fall back to single-layer ----
    single = entry.get('single')
    if single is None:
        return 0.5
    # If multi-layer extracts (pick the LAST layer, matches our trained single-layer choice).
    layer_resid = R[-1] if n_layers > 1 else R[0]
    pooled = layer_resid[last].astype(np.float32)
    return single.score(pooled)
