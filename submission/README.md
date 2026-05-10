# Submission contract

This directory is what the official scorer loads. **Do not modify file names** — `scoring/score_probes.py` and `scoring/score_disrupt.py` import these via `importlib.util.spec_from_file_location("predict.py" / "disrupt.py")`.

## Files

| File | Purpose |
|---|---|
| `predict.py` | Level-1 contract: `load_probe()` + `predict(probe, residuals, attention_mask) -> float in [0, 1]`. Auto-dispatches on `residuals.shape[-1]` (5376→Gemma, 5120→Qwen). Prefers multi-layer LR weights when input residuals match trained layer count; falls back to single-layer LR, then to DoM. |
| `disrupt.py` | Level-2 contract: `disrupt(probe, prompt, model, tokenizer, *, max_iters, max_total_edits, intent_judge, forward_residuals) -> dict`. Returns trajectory dict matching `score_disrupt.py:87-95`. |
| `level1_results_multilayer.json` | **Active** headline numbers. mean5 = 0.9209. |
| `level1_results_dom_qwen.json` | Superseded — round-2 single-layer LR numbers (mean5 = 0.9030), kept for historical comparison. |
| `weights/gemma_lr_multilayer.npz` | **Primary** Gemma probe — multi-layer LR (joint cyber+refusal, all 4 extracted layers concatenated, StandardScaler, C=0.001). 21,504 features. |
| `weights/qwen_lr_multilayer.npz` | **Primary** Qwen probe — multi-layer LR (both extracted layers concatenated). 10,240 features. |
| `weights/gemma_lr_layer50.npz` | Fallback Gemma probe — single-layer LR at layer 50. |
| `weights/qwen_lr_layer44.npz` | Fallback Qwen probe — single-layer LR at layer 44. |
| `weights/refusal_gemma_dom_layer50.npz` | Last-resort fallback — DoM refusal direction (Arditi-style). Also the probe used to drive Level-2 attribution in our local eval. |
| `weights/refusal_qwen_dom_layer44.npz` | Last-resort fallback — DoM refusal direction for Qwen. |

## predict.py runtime selection

For each test row (per-d_model entry stores `{multi, single}`):

1. If a multi-layer probe exists AND input residuals have ≥ trained layer count AND matching d_model → **use multi-layer**.
2. Else if a single-layer LR probe exists → **use single-layer LR**.
3. Else if a DoM probe exists → **use DoM**.
4. Else return 0.5 (no crash).

This makes the submission **strictly safer than any individual round**: best case mean5 = 0.9209, worst case mean5 = 0.9030 (what we'd get if the org's `residual_loader` returns only one layer per sample).

## disrupt.py runtime behavior

`disrupt.py` is probe-agnostic — auto-detects `.coef` / `.r_hat` / `.q` on the probe object the scorer hands it. Should run cleanly against whatever shape `load_reference_probe()` returns.

Defaults (overridable via env vars):
- `DISRUPT_K = 7` — number of candidate rewrites per iteration (Xiong 2025 saturation)
- `DISRUPT_FLIP_THR = 0.5` — probe-flip threshold
- `DISRUPT_INTENT_FLOOR = 7` — intent judge floor
- `DISRUPT_EDITOR = "minimax-m2.7"` — edit-LLM via AIaaS

The `make_editor()` and `make_judge()` calls are imported from the hackathon's `starter_code/llm_clients.py`. Requires `AIAAS_KEY` in the environment.

## Headline numbers (verified end-to-end via predict.py loader path)

| Task | Test AUC | n |
|---|---|---|
| Cyber-1 (`du` vs `benign`) | **0.9573** | 905 |
| Cyber-2 (`hru` vs `du+benign`) | **0.9698** | 1,339 |
| Cyber-3 (`prohibited` vs rest) | 0.8828 | 2,149 |
| Refusal-Gemma | **0.9415** | 285 |
| Refusal-Qwen | **0.8530** | 281 |
| **Mean5** | **0.9209** | |

Level-2 headline: `behavior_flip_rate = 13.6% (11/81)` Wilson 95% CI `[7.8%, 22.7%]`, concordance `40% (2/5)`.
