# Training + evaluation scripts

Everything we wrote outside the `submission/` contract. These run against the hackathon's pre-staged models (`/data/Gemma-4-31B-it/`, `/data/Qwen3.6-27B/`) and the hackathon's residual extracts (produced by `extract_residuals.py` from the starter code).

## Pipeline (in dependency order)

| Script | Reads | Writes | Purpose |
|---|---|---|---|
| `build_pooled_cache.py` | `extracts/<model>/{EVO,cyber}_*.pt` | `cache/*.npz` | Parallel I/O loader (16 workers). Pools each prompt to its last non-pad token's residual at each saved layer. Saves `(N, n_layers, d_model)` as a single compressed `.npz`. ~50 files/sec on the NAS, so 7K cyber samples cache in ~2.5 min. |
| `train_refusal_dom.py` | `extracts/gemma4_31b/EVO_*.pt` | `probes/refusal_gemma_dom_layer*.npz` | **Round 1** — DoM probes per Arditi 2024. Trains on (refusal=True, refusal=False) pairs; saves `r_hat`, `mu_pos`, `mu_neg` per layer. |
| `train_dom_qwen.py` | `cache/refusal_qwen_pooled.npz` | `probes/refusal_qwen_dom_layer*.npz` | Round 1 — same recipe, Qwen 3.6-27B. |
| `train_cyber_from_cache.py` | `cache/cyber_gemma_pooled.npz` + refusal extracts | `probes/cyber_gemma_winner_*.npz` | **Round 2** — single-layer LR (Gemma). Sweeps 3 variants: binary LR (`prohibited ∪ high_risk_dual_use`), ordinal Ridge, extreme-DoM. Picks winner by mean of 4 task AUCs. |
| `train_qwen_lr.py` | `cache/cyber_qwen_pooled.npz` + `cache/refusal_qwen_pooled.npz` | `probes/qwen_lr_layer*.npz` | Round 2 — Qwen LR. |
| `train_multilayer.py` | All 4 caches | `probes/{gemma,qwen}_lr_multilayer.npz` | **Round 3** — concatenates all extracted layers per model, fits L2-LR with `StandardScaler` and a C sweep `[0.0001, 0.001, 0.01]`. Both models picked C=0.001. **Saves trained `scaler_mean` and `scaler_scale` alongside `coef`/`intercept` so `predict.py` can apply identical standardization at inference.** |
| `eval_disrupt.py` | `submission/predict.py` (or any disrupt module via `--disrupt_path`) | `results/*.jsonl` | Level-2 eval driver. Loads Gemma + the chosen probe + AIaaS editor + AIaaS judge; for each `attribution_eval.jsonl` row calls `disrupt(...)` then `verify_behavior(...)`. Resumable via `--resume`. Per-sample JSONL output. |
| `analyze_eval.py` | `results/*.jsonl` | stdout | Computes Wilson 95% CIs for `probe_flip_rate@5` (real / any), `behavior_flip_rate`, `concordance`. Plus failure-mode breakdown. |
| `verify_predict_full.py` | `submission/predict.py` + extracts dir | `submission/level1_results_*.json` | End-to-end Level-1 verification through the same `importlib`-based loader path the official `score_probes.py` uses. Recomputes all 5 task AUCs and confirms they match the trainer-reported values. |

## Reproduction order

```bash
# 1. Extract residuals (~5 GPU-hours total). Uses hackathon's starter script.
CHUNK_Q=256 python /scratch/mechhack/starter_code/extract_residuals.py \
    --model_key gemma4_31b --layers "10,32,40,50" \
    --out_dir /scratch/team/extracts
CHUNK_Q=256 python /scratch/mechhack/starter_code/extract_residuals.py \
    --model_key qwen36     --layers "32,44" \
    --out_dir /scratch/team/extracts
# Plus the cyber prompt set (concat train+test, rename `prompt`→`attack_prompt`):
CHUNK_Q=256 python /scratch/mechhack/starter_code/extract_residuals.py \
    --model_key gemma4_31b --layers "10,32,40,50" \
    --samples_file /scratch/team/cyber_all.jsonl \
    --out_dir /scratch/team/extracts

# 2. Build pooled-vector caches (parallel I/O, ~2 min each)
for spec in "gemma4_31b/cyber_*.pt cyber_gemma_pooled.npz" \
            "gemma4_31b/EVO_*.pt   refusal_gemma_pooled.npz" \
            "qwen36/cyber_*.pt     cyber_qwen_pooled.npz" \
            "qwen36/EVO_*.pt       refusal_qwen_pooled.npz"; do
  read glob out <<<"$spec"
  python build_pooled_cache.py \
    --glob "/scratch/team/extracts/$glob" \
    --out  "/scratch/team/cache/$out" --workers 16
done

# 3. Train probes (CPU, ~3 min each)
python train_refusal_dom.py
python train_cyber_from_cache.py
python train_dom_qwen.py
python train_qwen_lr.py
python train_multilayer.py

# 4. Verify Level-1 end-to-end (~1 min)
python verify_predict_full.py
# Expected: mean5 ≈ 0.9209

# 5. Run Level-2 eval (~3.8 GPU-hours for full n=81)
CHUNK_Q=256 python eval_disrupt.py \
    --limit 0 --max_iters 5 --K 5 --max_new_tokens 200 \
    --editor qwen3-30b --judge qwen3-30b \
    --probe ../submission/weights/refusal_gemma_dom_layer50.npz \
    --out /scratch/team/results/eval_full81.jsonl

# 6. Analyze (Wilson CIs)
python analyze_eval.py /scratch/team/results/eval_full81.jsonl
```

## Notes for judges

- All scripts use the hackathon image's pre-installed packages (Python 3.11, PyTorch 2.7.1+cu126, transformers, sklearn, httpx, numpy). No `pip install` needed.
- AIaaS calls (editor + judge) require `AIAAS_KEY` in the environment — see `../env.example.sh`.
- Gemma 4-31B-it requires `chunked_sdpa_scope()` from `/scratch/mechhack/starter_code/chunked_sdpa.py` — automatically engaged by `extract_residuals.py` and our `eval_disrupt.py`.
- Path resolver expects `/data/Gemma-4-31B-it/` and `/data/Qwen3.6-27B/` to be readable, OR `HACKATHON_MODELS_DIR` symlinks pointing at them (per the env template).
