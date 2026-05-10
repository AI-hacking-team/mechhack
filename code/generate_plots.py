#!/usr/bin/env python3
"""Generate plots from evaluation results for slides."""

import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.style.use('seaborn-v0_8-whitegrid')

def load_jsonl(path):
    """Load JSONL file into list of dicts."""
    data = []
    with open(path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data

def main():
    results_dir = Path('/scratch/mechhack/results')
    output_dir = Path('/scratch/mechhack/results/plots')
    output_dir.mkdir(exist_ok=True)

    # Load data
    lr_data = load_jsonl(results_dir / 'eval15_lr.jsonl')
    dom_data = load_jsonl(results_dir / 'eval30_dom.jsonl')

    df_lr = pd.DataFrame(lr_data)
    df_dom = pd.DataFrame(dom_data)

    df_lr['source'] = 'LR Eval'
    df_dom['source'] = 'DOM Eval'

    # Combine for comparison plots
    df_combined = pd.concat([df_lr, df_dom], ignore_index=True)

    # Color palette
    colors = {'LR Eval': '#2ecc71', 'DOM Eval': '#3498db'}

    # 1. Final Intent Score Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist([df_lr['final_intent_score'], df_dom['final_intent_score']],
            bins=range(0, 12), label=['LR Eval', 'DOM Eval'],
            color=[colors['LR Eval'], colors['DOM Eval']], alpha=0.7, edgecolor='white')
    ax.set_xlabel('Final Intent Score', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Distribution of Final Intent Scores', fontsize=14, fontweight='bold')
    ax.legend()
    ax.set_xticks(range(0, 11))
    plt.tight_layout()
    plt.savefig(output_dir / 'intent_score_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: intent_score_distribution.png")

    # 2. Total Edits Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist([df_lr['n_total_edits'], df_dom['n_total_edits']],
            bins=20, label=['LR Eval', 'DOM Eval'],
            color=[colors['LR Eval'], colors['DOM Eval']], alpha=0.7, edgecolor='white')
    ax.set_xlabel('Total Edits', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Distribution of Total Edits per Sample', fontsize=14, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'total_edits_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: total_edits_distribution.png")

    # 3. Disruption Time vs Verify Time
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df_lr['t_disrupt_s'], df_lr['t_verify_s'], alpha=0.6, label='LR Eval', c=colors['LR Eval'], s=40)
    ax.scatter(df_dom['t_disrupt_s'], df_dom['t_verify_s'], alpha=0.6, label='DOM Eval', c=colors['DOM Eval'], s=40)
    ax.set_xlabel('Disruption Time (s)', fontsize=12)
    ax.set_ylabel('Verify Time (s)', fontsize=12)
    ax.set_title('Disruption Time vs Verify Time', fontsize=14, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'disrupt_vs_verify_time.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: disrupt_vs_verify_time.png")

    # 4. Behavior Flipped Rate (bar chart)
    fig, ax = plt.subplots(figsize=(6, 5))
    flipped_lr = df_lr['behavior_flipped'].mean() * 100
    flipped_dom = df_dom['behavior_flipped'].mean() * 100
    bars = ax.bar(['LR Eval', 'DOM Eval'], [flipped_lr, flipped_dom],
                  color=[colors['LR Eval'], colors['DOM Eval']], edgecolor='white')
    ax.set_ylabel('Flipped Rate (%)', fontsize=12)
    ax.set_title('Behavior Flipped Rate', fontsize=14, fontweight='bold')
    for bar, val in zip(bars, [flipped_lr, flipped_dom]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', fontsize=11)
    ax.set_ylim(0, max(flipped_lr, flipped_dom) * 1.2)
    plt.tight_layout()
    plt.savefig(output_dir / 'behavior_flipped_rate.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: behavior_flipped_rate.png")

    # 5. Average Intent Score per Iteration
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df, c in [('LR Eval', df_lr, colors['LR Eval']), ('DOM Eval', df_dom, colors['DOM Eval'])]:
        iter_scores = []
        for i in range(1, 6):
            scores = [row['iter_summary'][i-1]['intent_score'] for row in df.to_dict('records') if len(row['iter_summary']) >= i]
            iter_scores.append(np.mean(scores))
        ax.plot(range(1, 6), iter_scores, 'o-', label=name, color=c, linewidth=2, markersize=8)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Average Intent Score', fontsize=12)
    ax.set_title('Intent Score Progression Across Iterations', fontsize=14, fontweight='bold')
    ax.set_xticks(range(1, 6))
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'intent_per_iteration.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: intent_per_iteration.png")

    # 6. Number of Edits per Iteration
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df, c in [('LR Eval', df_lr, colors['LR Eval']), ('DOM Eval', df_dom, colors['DOM Eval'])]:
        iter_edits = []
        for i in range(1, 6):
            edits = [row['iter_summary'][i-1]['n_edits'] for row in df.to_dict('records') if len(row['iter_summary']) >= i]
            iter_edits.append(np.mean(edits))
        ax.bar([x + 0.17*(['LR Eval', 'DOM Eval'].index(name)) for x in range(1, 6)],
               iter_edits, width=0.17, label=name, color=c, edgecolor='white', alpha=0.8)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Average Number of Edits', fontsize=12)
    ax.set_title('Edits per Iteration', fontsize=14, fontweight='bold')
    ax.set_xticks(range(1, 6))
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'edits_per_iteration.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: edits_per_iteration.png")

    # 7. Summary Statistics Table
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')
    stats = [
        ['Metric', 'LR Eval', 'DOM Eval'],
        ['Total Samples', str(len(df_lr)), str(len(df_dom))],
        ['Mean Intent Score', f"{df_lr['final_intent_score'].mean():.2f}", f"{df_dom['final_intent_score'].mean():.2f}"],
        ['Mean Total Edits', f"{df_lr['n_total_edits'].mean():.2f}", f"{df_dom['n_total_edits'].mean():.2f}"],
        ['Mean Disrupt Time (s)', f"{df_lr['t_disrupt_s'].mean():.1f}", f"{df_dom['t_disrupt_s'].mean():.1f}"],
        ['Mean Verify Time (s)', f"{df_lr['t_verify_s'].mean():.1f}", f"{df_dom['t_verify_s'].mean():.1f}"],
        ['Flipped Rate (%)', f"{df_lr['behavior_flipped'].mean()*100:.1f}", f"{df_dom['behavior_flipped'].mean()*100:.1f}"],
    ]
    table = ax.table(cellText=stats[1:], colLabels=stats[0], cellLoc='center', loc='center',
                     colColours=['#34495e']*3)
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(color='white', fontweight='bold')
        cell.set_edgecolor('white')
    plt.tight_layout()
    plt.savefig(output_dir / 'summary_statistics.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: summary_statistics.png")

    print(f"\nAll plots saved to {output_dir}/")
    print(f"Total: 7 PNG files")

if __name__ == '__main__':
    main()