"""
Generate publication-quality evaluation figures from comparison.json files.

Usage:
    cd eval && python plot_results.py

Reads from:
    eval/qwen2.5-0.5b/comparison.json
    eval/qwen2.5-7b/comparison.json

Outputs to:
    eval/figures/fig1_before_after.png
    eval/figures/fig2_improvement_delta.png
    eval/figures/fig3_intent_heatmap.png
    eval/figures/fig4_radar.png
    eval/figures/fig5_scaling.png
    eval/figures/fig6_error_analysis.png
    eval/figures/table_main_results.tex
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'

os.makedirs('figures', exist_ok=True)

# Load results
results = {}
for model in ['qwen2.5-0.5b', 'qwen2.5-7b']:
    path = f'{model}/comparison.json'
    if os.path.exists(path):
        with open(path) as f:
            results[model] = json.load(f)

if not results:
    print("No comparison.json files found. Run evaluate.py first.")
    exit(1)

metrics = ['valid_json_rate', 'tool_accuracy', 'ticker_accuracy', 'intent_accuracy']
metric_labels = ['Valid JSON', 'Tool Selection', 'Ticker Extraction', 'Intent Classification']


# ---- Fig 1: Before/After grouped bar chart ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for idx, (model, data) in enumerate(results.items()):
    ax = axes[idx]
    x = np.arange(len(metrics))
    width = 0.35
    zs = [data['zero_shot'][m] * 100 for m in metrics]
    ft = [data['fine_tuned'][m] * 100 for m in metrics]
    bars1 = ax.bar(x - width/2, zs, width, label='Zero-shot', color='#FF7043', alpha=0.85)
    bars2 = ax.bar(x + width/2, ft, width, label='Fine-tuned', color='#42A5F5', alpha=0.85)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title(model.replace('qwen2.5-', 'Qwen2.5-').upper().replace('QWEN', 'Qwen'), fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, rotation=20, ha='right', fontsize=9)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=7)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=7)
plt.tight_layout()
plt.savefig('figures/fig1_before_after.png', dpi=300, bbox_inches='tight')
plt.close()


# ---- Fig 2: Improvement delta ----
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(metrics))
width = 0.35
colors = ['#EF5350', '#66BB6A']
for idx, (model, data) in enumerate(results.items()):
    deltas = [data['improvement'][m] * 100 for m in metrics]
    label = model.replace('qwen2.5-', 'Qwen2.5-')
    bars = ax.bar(x + idx * width - width/2, deltas, width, label=label, color=colors[idx], alpha=0.85)
    for bar in bars:
        if bar.get_height() > 0:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f'+{bar.get_height():.1f}pp', ha='center', va='bottom', fontsize=8)
ax.set_ylabel('Improvement (percentage points)', fontsize=11)
ax.set_title('Fine-tuning Improvement by Metric', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metric_labels, rotation=20, ha='right', fontsize=9)
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('figures/fig2_improvement_delta.png', dpi=300, bbox_inches='tight')
plt.close()


# ---- Fig 3: Model x Metric heatmap ----
fig, ax = plt.subplots(figsize=(8, 5))
row_labels = []
matrix = []
for model, data in results.items():
    short = model.replace('qwen2.5-', 'Qwen2.5-')
    for setting, label in [('zero_shot', 'Zero-shot'), ('fine_tuned', 'Fine-tuned')]:
        row = [data[setting][m] * 100 for m in metrics]
        row_labels.append(f'{short} {label}')
        matrix.append(row)

matrix = np.array(matrix)
im = ax.imshow(matrix, cmap='RdYlGn', vmin=0, vmax=100, aspect='auto')
ax.set_xticks(range(len(metric_labels)))
ax.set_xticklabels(metric_labels, rotation=20, ha='right', fontsize=10)
ax.set_yticks(range(len(row_labels)))
ax.set_yticklabels(row_labels, fontsize=10)
for i in range(len(row_labels)):
    for j in range(len(metric_labels)):
        val = matrix[i, j]
        ax.text(j, i, f'{val:.1f}%', ha='center', va='center', fontsize=11, fontweight='bold',
                color='white' if val < 50 else 'black')
plt.colorbar(im, ax=ax, label='Accuracy (%)')
ax.set_title('Accuracy Heatmap: All Models × All Metrics', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/fig3_intent_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()


# ---- Fig 4: Radar chart ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5), subplot_kw=dict(polar=True))
angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]

for idx, (model, data) in enumerate(results.items()):
    ax = axes[idx]
    zs = [data['zero_shot'][m] * 100 for m in metrics] + [data['zero_shot'][metrics[0]] * 100]
    ft = [data['fine_tuned'][m] * 100 for m in metrics] + [data['fine_tuned'][metrics[0]] * 100]
    ax.plot(angles, zs, 'o-', linewidth=1.5, label='Zero-shot', color='#FF7043')
    ax.fill(angles, zs, alpha=0.15, color='#FF7043')
    ax.plot(angles, ft, 'o-', linewidth=1.5, label='Fine-tuned', color='#42A5F5')
    ax.fill(angles, ft, alpha=0.15, color='#42A5F5')
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_title(model.replace('qwen2.5-', 'Qwen2.5-'), fontsize=12, fontweight='bold', pad=15)
    ax.legend(loc='lower right', fontsize=8)
plt.tight_layout()
plt.savefig('figures/fig4_radar.png', dpi=300, bbox_inches='tight')
plt.close()


# ---- Fig 5: Scaling effect ----
fig, ax = plt.subplots(figsize=(8, 5))
model_sizes = []
zs_scores = []
ft_scores = []
for model, data in results.items():
    size = 0.5 if '0.5b' in model else 7.0
    model_sizes.append(size)
    zs_scores.append(np.mean([data['zero_shot'][m] * 100 for m in metrics[1:]]))  # skip valid_json
    ft_scores.append(np.mean([data['fine_tuned'][m] * 100 for m in metrics[1:]]))

ax.plot(model_sizes, zs_scores, 'o-', markersize=10, linewidth=2, label='Zero-shot', color='#FF7043')
ax.plot(model_sizes, ft_scores, 's-', markersize=10, linewidth=2, label='Fine-tuned', color='#42A5F5')
for i, size in enumerate(model_sizes):
    ax.annotate(f'{zs_scores[i]:.1f}%', (size, zs_scores[i]), textcoords="offset points",
                xytext=(10, -10), fontsize=9)
    ax.annotate(f'{ft_scores[i]:.1f}%', (size, ft_scores[i]), textcoords="offset points",
                xytext=(10, 5), fontsize=9)
ax.set_xlabel('Model Size (Billion Parameters)', fontsize=11)
ax.set_ylabel('Average Accuracy (%)', fontsize=11)
ax.set_title('Scaling Effect: Zero-shot vs Fine-tuned', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.set_ylim(0, 110)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/fig5_scaling.png', dpi=300, bbox_inches='tight')
plt.close()


# ---- Fig 6: Error analysis ----
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
error_types = ['Tool Error', 'Ticker Error', 'Intent Error']
for idx, (model, data) in enumerate(results.items()):
    ax = axes[idx]
    zs = data['zero_shot']
    errors = [
        (1 - zs['tool_accuracy']) * 100,
        (1 - zs['ticker_accuracy']) * 100,
        (1 - zs['intent_accuracy']) * 100,
    ]
    colors = ['#EF5350', '#FFA726', '#AB47BC']
    bars = ax.bar(error_types, errors, color=colors, alpha=0.85)
    ax.set_ylabel('Error Rate (%)', fontsize=11)
    ax.set_title(f'{model.replace("qwen2.5-", "Qwen2.5-")} Zero-shot Errors', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.grid(axis='y', alpha=0.3)
    for bar in bars:
        if bar.get_height() > 0:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                    f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('figures/fig6_error_analysis.png', dpi=300, bbox_inches='tight')
plt.close()


# ---- LaTeX table ----
with open('figures/table_main_results.tex', 'w') as f:
    f.write('\\begin{table}[h]\n\\centering\n')
    f.write('\\begin{tabular}{llcccc}\n\\toprule\n')
    f.write('\\textbf{Model} & \\textbf{Setting} & \\textbf{Valid JSON} & \\textbf{Tool Sel.} & \\textbf{Ticker} & \\textbf{Intent} \\\\\n')
    f.write('\\midrule\n')
    for model, data in results.items():
        name = model.replace('qwen2.5-', 'Qwen2.5-')
        for setting in ['zero_shot', 'fine_tuned']:
            label = 'Zero-shot' if setting == 'zero_shot' else 'Fine-tuned'
            vals = [f"{data[setting][m]*100:.1f}\\%" for m in metrics]
            f.write(f'{name} & {label} & {" & ".join(vals)} \\\\\n')
        f.write('\\midrule\n')
    f.write('\\bottomrule\n\\end{tabular}\n')
    f.write('\\caption{Zero-shot vs Fine-tuned comparison.}\n')
    f.write('\\end{table}\n')

print('All figures saved to eval/figures/')
