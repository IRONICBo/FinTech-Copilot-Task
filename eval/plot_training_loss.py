"""Plot training loss curve from trainer_state.json for slides."""
import json
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'

with open('../fine_tuning/model/checkpoints/checkpoint-400/trainer_state.json') as f:
    state = json.load(f)

steps, losses, grad_norms, lrs = [], [], [], []
eval_steps, eval_losses = [], []

for entry in state['log_history']:
    if 'loss' in entry:
        steps.append(entry['step'])
        losses.append(entry['loss'])
        grad_norms.append(entry['grad_norm'])
        lrs.append(entry['learning_rate'])
    if 'eval_loss' in entry:
        eval_steps.append(entry['step'])
        eval_losses.append(entry['eval_loss'])

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# Training loss
ax = axes[0]
ax.plot(steps, losses, color='#2196F3', linewidth=1.5, label='Train Loss')
ax.scatter(eval_steps, eval_losses, color='#F44336', s=80, zorder=5, marker='*', label='Eval Loss')
ax.set_xlabel('Step', fontsize=11)
ax.set_ylabel('Loss', fontsize=11)
ax.set_title('Training & Eval Loss', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.3)
ax.axvline(x=200, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
ax.text(200, max(losses)*0.9, 'Epoch 1', ha='center', fontsize=8, color='gray')

# Gradient norm
ax = axes[1]
ax.plot(steps, grad_norms, color='#FF9800', linewidth=1.5)
ax.set_xlabel('Step', fontsize=11)
ax.set_ylabel('Gradient Norm', fontsize=11)
ax.set_title('Gradient Norm', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.axvline(x=200, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)

# Learning rate
ax = axes[2]
ax.plot(steps, [lr * 1e4 for lr in lrs], color='#4CAF50', linewidth=1.5)
ax.set_xlabel('Step', fontsize=11)
ax.set_ylabel('Learning Rate (×1e-4)', fontsize=11)
ax.set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.axvline(x=200, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)

plt.tight_layout()
for ext in ['png', 'pdf']:
    plt.savefig(f'figures/fig7_training_curves.{ext}', dpi=300, bbox_inches='tight')
print('Saved fig7_training_curves.png/.pdf')
