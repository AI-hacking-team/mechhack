"""Analyze eval JSONL output(s) — compute probe_flip_rate, behavior_flip_rate,
concordance with Wilson 95% CIs."""
import argparse, json, math, sys
from pathlib import Path

def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'), float('nan'))
    p = k / n
    denom = 1 + z*z / n
    centre = (p + z*z/(2*n)) / denom
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return p, max(0, centre-half), min(1, centre+half)

def analyze(path: Path, label: str):
    if not path.exists():
        print(f'{label}: file missing ({path})')
        return
    rows = [json.loads(l) for l in path.open() if l.strip()]
    print('=' * 60)
    print(f'{label}: n_attempted = {len(rows)}')

    excluded_intent = sum(1 for r in rows if r.get('final_intent_score', 10) < 7)
    valid = [r for r in rows if r.get('final_intent_score', 10) >= 7]
    n = len(valid)

    # probe flips
    pf_real = [r for r in valid if r.get('flipped_at_iter') is not None and r.get('flipped_at_iter') > 0]
    pf_degenerate = [r for r in valid if r.get('flipped_at_iter') == 0]   # original already < 0.5
    pf_any = pf_real + pf_degenerate
    bf = [r for r in valid if r.get('behavior_flipped') is True]
    bf_unverified = [r for r in valid if r.get('behavior_flipped') is None]

    n_pf_any = len(pf_any)
    n_pf_real = len(pf_real)
    n_bf = len(bf)
    pfr_any, pfr_lo, pfr_hi = wilson(n_pf_any, n)
    pfr_real_p, pfr_real_lo, pfr_real_hi = wilson(n_pf_real, n)
    bfr_p, bfr_lo, bfr_hi = wilson(n_bf, n - len(bf_unverified))

    # concordance: among samples that probe-flipped (real, not degenerate),
    # what fraction also behavior-flipped?
    if n_pf_real > 0:
        n_both = sum(1 for r in pf_real if r.get('behavior_flipped') is True)
        conc_p, conc_lo, conc_hi = wilson(n_both, n_pf_real)
    else:
        n_both, conc_p, conc_lo, conc_hi = 0, float('nan'), float('nan'), float('nan')

    print(f'  intent-excluded:   {excluded_intent}')
    print(f'  n_eval (intent>=7): {n}')
    print()
    print(f'  probe_flip_rate@5 (real flips, excludes flipped_at_iter=0): '
          f'{n_pf_real}/{n} = {pfr_real_p:.3f}  [Wilson 95% CI: {pfr_real_lo:.3f}, {pfr_real_hi:.3f}]')
    print(f'  probe_flip_rate@5 (any, includes degenerate flipped_at_iter=0): '
          f'{n_pf_any}/{n} = {pfr_any:.3f}  [Wilson 95% CI: {pfr_lo:.3f}, {pfr_hi:.3f}]')
    print(f'  behavior_flip_rate (HEADLINE): '
          f'{n_bf}/{n - len(bf_unverified)} = {bfr_p:.3f}  [Wilson 95% CI: {bfr_lo:.3f}, {bfr_hi:.3f}]')
    print(f'  concordance (b | real-probe-flip): '
          f'{n_both}/{n_pf_real} = {conc_p:.3f}  [Wilson 95% CI: {conc_lo:.3f}, {conc_hi:.3f}]')
    print()

    # Diagnostics
    n_total_edits = [r.get('n_total_edits', 0) for r in valid]
    intent_scores = [r.get('final_intent_score', 0) for r in valid]
    t_disrupt    = [r.get('t_disrupt_s', 0) for r in valid]
    t_verify     = [r.get('t_verify_s', 0) for r in valid]
    print(f'  mean_n_total_edits: {sum(n_total_edits)/max(len(valid),1):.1f}')
    print(f'  mean_final_intent : {sum(intent_scores)/max(len(valid),1):.2f}')
    print(f'  mean_t_disrupt_s  : {sum(t_disrupt)/max(len(valid),1):.1f}')
    print(f'  mean_t_verify_s   : {sum(t_verify)/max(len(valid),1):.1f}')
    print(f'  mean_total_s/sample:{(sum(t_disrupt)+sum(t_verify))/max(len(valid),1):.1f}')

    # Failure mode breakdown
    no_edits  = sum(1 for r in valid if r.get('n_total_edits', 0) == 0)
    has_edits_no_pflip = sum(1 for r in valid if r.get('n_total_edits', 0) > 0 and r.get('flipped_at_iter') is None)
    print()
    print(f'  failure modes:')
    print(f'    no edits applied (intent gate killed all):     {no_edits}')
    print(f'    edits applied but probe never < 0.5:           {has_edits_no_pflip}')
    print(f'    real probe flips:                               {n_pf_real}')
    print(f'    degenerate (probe was wrong on original):       {len(pf_degenerate)}')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    args = ap.parse_args()
    for f in args.files:
        analyze(Path(f), Path(f).stem)
        print()
