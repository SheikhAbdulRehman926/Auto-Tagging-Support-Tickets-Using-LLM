"""Generate sample visualization images for Task 5 results"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

categories = ['Technical\nIssue', 'Billing\nQuestion', 'Feature\nRequest', 
              'Account\nProblem', 'Bug\nReport', 'General\nInquiry']

# Performance Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

methods = ['Zero-Shot', 'Few-Shot', 'Fine-Tuned']
accuracies = [0.72, 0.78, 0.85]
f1_scores = [0.70, 0.76, 0.84]

x = np.arange(len(methods))
width = 0.35

bars1 = axes[0].bar(x - width/2, accuracies, width, label='Accuracy', color='#3498db', alpha=0.8)
bars2 = axes[0].bar(x + width/2, f1_scores, width, label='F1-Score (Weighted)', color='#2ecc71', alpha=0.8)

axes[0].set_ylabel('Score', fontsize=12)
axes[0].set_title('Performance Comparison: Zero-Shot vs Few-Shot vs Fine-Tuned', fontsize=12, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(methods)
axes[0].legend(fontsize=11)
axes[0].set_ylim([0, 1])
axes[0].grid(axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)

per_category_f1 = [0.88, 0.85, 0.82, 0.84, 0.86, 0.83]
axes[1].bar(range(len(categories)), per_category_f1, color='steelblue', alpha=0.8, edgecolor='black')
axes[1].set_xticks(range(len(categories)))
axes[1].set_xticklabels(categories, rotation=45, ha='right')
axes[1].set_ylabel('F1-Score', fontsize=12)
axes[1].set_title('F1-Score by Category (Fine-Tuned)', fontsize=12, fontweight='bold')
axes[1].set_ylim([0, 1])
axes[1].grid(axis='y', alpha=0.3)

for i, score in enumerate(per_category_f1):
    axes[1].text(i, score + 0.02, f'{score:.3f}', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('performance_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# Confusion Matrix
cm = np.array([[78, 3, 2, 1, 2, 1], 
               [4, 82, 1, 2, 0, 2],
               [2, 1, 81, 1, 2, 1],
               [1, 2, 1, 79, 1, 2],
               [2, 0, 2, 1, 80, 1],
               [1, 2, 1, 2, 1, 82]])

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories)
plt.title('Confusion Matrix - Fine-Tuned Model', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# Top-3 Accuracy
fig, ax = plt.subplots(figsize=(10, 6))
methods = ['Zero-Shot', 'Few-Shot', 'Fine-Tuned']
top3_accuracies = [0.89, 0.93, 0.96]

bars = ax.bar(methods, top3_accuracies, color=['#3498db', '#2ecc71', '#9b59b6'], alpha=0.8, edgecolor='black')
ax.set_ylabel('Top-3 Accuracy', fontsize=12)
ax.set_title('Top-3 Prediction Accuracy Comparison', fontsize=14, fontweight='bold')
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3)

for bar, acc in zip(bars, top3_accuracies):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{acc:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('top3_accuracy.png', dpi=300, bbox_inches='tight')
plt.close()

print("Visualizations generated successfully!")
