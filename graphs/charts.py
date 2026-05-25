import matplotlib.pyplot as plt
import numpy as np
import os


def generate_model_comparison_charts(output_dir="graphs"):
    """
    Generate comprehensive bar charts comparing ResNet18 vs DenseNet121 performance.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Model performance data
    models = ['ResNet18', 'DenseNet121']
    
    # Overall metrics
    overall_accuracy = [99.0, 88.46]
    overall_roc_auc = [99.0, 96.0]
    
    # Class-specific metrics for NORMAL
    normal_precision = [99.0, 99.0]
    normal_recall = [99.0, 70.0]
    normal_f1 = [99.0, 82.0]
    
    # Class-specific metrics for PNEUMONIA
    pneumonia_precision = [99.0, 85.0]
    pneumonia_recall = [99.0, 99.0]
    pneumonia_f1 = [99.0, 92.0]
    
    # Support (sample counts)
    resnet_support = {'normal': 476, 'pneumonia': 567}
    densenet_support = {'normal': 234, 'pneumonia': 390}
    
    # Print summary
    print("="*70)
    print("MODEL COMPARISON SUMMARY")
    print("="*70)
    print("\nResNet18:")
    print(f"  Overall Accuracy: {overall_accuracy[0]:.2f}%")
    print(f"  ROC AUC Score: {overall_roc_auc[0]:.2f}%")
    print(f"  NORMAL    - Precision: {normal_precision[0]:.2f}%, Recall: {normal_recall[0]:.2f}%, F1: {normal_f1[0]:.2f}% (Support: {resnet_support['normal']})")
    print(f"  PNEUMONIA - Precision: {pneumonia_precision[0]:.2f}%, Recall: {pneumonia_recall[0]:.2f}%, F1: {pneumonia_f1[0]:.2f}% (Support: {resnet_support['pneumonia']})")
    
    print("\nDenseNet121:")
    print(f"  Overall Accuracy: {overall_accuracy[1]:.2f}%")
    print(f"  ROC AUC Score: {overall_roc_auc[1]:.2f}%")
    print(f"  NORMAL    - Precision: {normal_precision[1]:.2f}%, Recall: {normal_recall[1]:.2f}%, F1: {normal_f1[1]:.2f}% (Support: {densenet_support['normal']})")
    print(f"  PNEUMONIA - Precision: {pneumonia_precision[1]:.2f}%, Recall: {pneumonia_recall[1]:.2f}%, F1: {pneumonia_f1[1]:.2f}% (Support: {densenet_support['pneumonia']})")
    print("="*70)
    
    # ===== MAIN CHART: All Metrics Comparison =====
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # All metrics to compare
    metrics = ['Accuracy', 'ROC AUC', 'Precision\n(Normal)', 'Recall\n(Normal)', 
               'F1 Score\n(Normal)', 'Precision\n(Pneumonia)', 'Recall\n(Pneumonia)', 
               'F1 Score\n(Pneumonia)']
    
    resnet_values = [overall_accuracy[0], overall_roc_auc[0], 
                     normal_precision[0], normal_recall[0], normal_f1[0],
                     pneumonia_precision[0], pneumonia_recall[0], pneumonia_f1[0]]
    
    densenet_values = [overall_accuracy[1], overall_roc_auc[1],
                       normal_precision[1], normal_recall[1], normal_f1[1],
                       pneumonia_precision[1], pneumonia_recall[1], pneumonia_f1[1]]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, resnet_values, width, label='ResNet18', 
                   color='#3498db', alpha=0.8, edgecolor='black', linewidth=1.2)
    bars2 = ax.bar(x + width/2, densenet_values, width, label='DenseNet121', 
                   color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1.2)
    
    ax.set_xlabel('Metrics', fontsize=13, weight='bold')
    ax.set_ylabel('Score (%)', fontsize=13, weight='bold')
    ax.set_title('Complete Model Performance Comparison\nResNet18 vs DenseNet121', 
                 fontsize=16, weight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.legend(fontsize=12, loc='lower left')
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                   f'{height:.1f}%' if height >= 10 else f'{height:.1f}',
                   ha='center', va='bottom', fontsize=9, weight='bold')
    
    # Add a horizontal line at 90% for reference
    ax.axhline(y=90, color='green', linestyle=':', alpha=0.5, linewidth=1.5, label='90% Threshold')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "model_comparison_all_metrics.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\nAll metrics comparison chart saved to: {output_path}")
    plt.show()
    
    # ===== CHART 2: Grouped by Class =====
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # NORMAL Class
    normal_metrics = ['Precision', 'Recall', 'F1 Score']
    x = np.arange(len(normal_metrics))
    width = 0.35
    
    resnet_normal = [normal_precision[0], normal_recall[0], normal_f1[0]]
    densenet_normal = [normal_precision[1], normal_recall[1], normal_f1[1]]
    
    bars1 = ax1.bar(x - width/2, resnet_normal, width, label='ResNet18', 
                    color='#3498db', alpha=0.8, edgecolor='black', linewidth=1.2)
    bars2 = ax1.bar(x + width/2, densenet_normal, width, label='DenseNet121', 
                    color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1.2)
    
    ax1.set_xlabel('Metrics', fontsize=12, weight='bold')
    ax1.set_ylabel('Score (%)', fontsize=12, weight='bold')
    ax1.set_title(f'NORMAL Class Performance\n(ResNet18: {resnet_support["normal"]} samples | DenseNet121: {densenet_support["normal"]} samples)', 
                  fontsize=13, weight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(normal_metrics, fontsize=11)
    ax1.legend(fontsize=11)
    ax1.set_ylim(0, 105)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%',
                    ha='center', va='bottom', fontsize=10, weight='bold')
    
    # PNEUMONIA Class
    pneumonia_metrics = ['Precision', 'Recall', 'F1 Score']
    
    resnet_pneumonia = [pneumonia_precision[0], pneumonia_recall[0], pneumonia_f1[0]]
    densenet_pneumonia = [pneumonia_precision[1], pneumonia_recall[1], pneumonia_f1[1]]
    
    bars1 = ax2.bar(x - width/2, resnet_pneumonia, width, label='ResNet18', 
                    color='#3498db', alpha=0.8, edgecolor='black', linewidth=1.2)
    bars2 = ax2.bar(x + width/2, densenet_pneumonia, width, label='DenseNet121', 
                    color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1.2)
    
    ax2.set_xlabel('Metrics', fontsize=12, weight='bold')
    ax2.set_ylabel('Score (%)', fontsize=12, weight='bold')
    ax2.set_title(f'PNEUMONIA Class Performance\n(ResNet18: {resnet_support["pneumonia"]} samples | DenseNet121: {densenet_support["pneumonia"]} samples)', 
                  fontsize=13, weight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(pneumonia_metrics, fontsize=11)
    ax2.legend(fontsize=11)
    ax2.set_ylim(0, 105)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%',
                    ha='center', va='bottom', fontsize=10, weight='bold')
    
    plt.suptitle('Class-Wise Performance Comparison', fontsize=16, weight='bold', y=1.02)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, "model_comparison_by_class.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Class-wise comparison chart saved to: {output_path}")
    plt.show()
    
    # ===== CHART 3: Radar Chart for Overall Comparison =====
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    categories = ['Accuracy', 'ROC AUC', 'Normal\nPrecision', 'Normal\nRecall', 
                  'Normal\nF1', 'Pneumonia\nPrecision', 'Pneumonia\nRecall', 'Pneumonia\nF1']
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    
    resnet_values_radar = resnet_values + [resnet_values[0]]
    densenet_values_radar = densenet_values + [densenet_values[0]]
    angles += angles[:1]
    
    ax.plot(angles, resnet_values_radar, 'o-', linewidth=2, label='ResNet18', color='#3498db')
    ax.fill(angles, resnet_values_radar, alpha=0.25, color='#3498db')
    
    ax.plot(angles, densenet_values_radar, 'o-', linewidth=2, label='DenseNet121', color='#e74c3c')
    ax.fill(angles, densenet_values_radar, alpha=0.25, color='#e74c3c')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'], fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.7)
    
    plt.title('Radar Chart: Model Performance Across All Metrics\nResNet18 vs DenseNet121', 
              fontsize=14, weight='bold', pad=30)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    
    output_path = os.path.join(output_dir, "model_comparison_radar.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Radar chart saved to: {output_path}")
    plt.show()
    
    print("\n" + "="*70)
    print("All comparison charts generated successfully!")
    print("="*70)


if __name__ == "__main__":
    generate_model_comparison_charts()