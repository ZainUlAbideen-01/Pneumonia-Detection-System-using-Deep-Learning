import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score, auc
from dataset_loader import get_dataloaders
from model import PneumoniaNet
import os


def generate_precision_recall_curve(model_path="best_model.pth", data_dir="chest_xray_split", output_dir="graphs"):
    """
    Generate Precision-Recall curve showing the trade-off between precision and recall.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Load test data
    _, _, test_loader = get_dataloaders(data_dir=data_dir, batch_size=32)

    # Load model
    model = PneumoniaNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Collect predictions and probabilities
    all_labels = []
    all_probs = []

    print("Collecting predictions...")
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Pneumonia probability

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Calculate precision-recall curve
    precision, recall, thresholds = precision_recall_curve(all_labels, all_probs)
    
    # Calculate average precision (AP) score
    ap_score = average_precision_score(all_labels, all_probs)
    
    # Calculate area under PR curve
    pr_auc = auc(recall, precision)
    
    print(f"\nAverage Precision (AP) Score: {ap_score:.4f}")
    print(f"Area Under PR Curve: {pr_auc:.4f}")
    
    # Find optimal point (closest to top-right corner)
    # Using F1 score as the criterion
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    optimal_idx = np.argmax(f1_scores)
    optimal_precision = precision[optimal_idx]
    optimal_recall = recall[optimal_idx]
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else thresholds[-1]
    optimal_f1 = f1_scores[optimal_idx]
    
    print(f"\nOptimal Operating Point:")
    print(f"  Threshold: {optimal_threshold:.3f}")
    print(f"  Precision: {optimal_precision:.4f}")
    print(f"  Recall: {optimal_recall:.4f}")
    print(f"  F1 Score: {optimal_f1:.4f}")

    # Plot Precision-Recall curve
    plt.figure(figsize=(10, 7))
    
    # Plot the PR curve
    plt.plot(recall, precision, linewidth=2, color='b', 
             label=f'PR Curve (AP = {ap_score:.4f}, AUC = {pr_auc:.4f})')
    
    # Plot optimal point
    plt.scatter(optimal_recall, optimal_precision, color='r', s=100, zorder=5,
                label=f'Optimal Point (F1 = {optimal_f1:.3f})')
    
    # Plot baseline (random classifier)
    baseline = np.sum(all_labels == 1) / len(all_labels)
    plt.axhline(y=baseline, color='gray', linestyle='--', alpha=0.5,
                label=f'Baseline (Random Classifier = {baseline:.3f})')
    
    # Add iso-F1 curves
    f_scores = np.linspace(0.2, 0.9, num=8)
    for f_score in f_scores:
        x = np.linspace(0.01, 1)
        y = f_score * x / (2 * x - f_score)
        y[y < 0] = 0
        y[y > 1] = np.nan
        plt.plot(x, y, color='gray', alpha=0.2, linestyle=':', linewidth=0.8)
        plt.annotate(f'F1={f_score:.1f}', xy=(0.9, y[-10]), fontsize=8, alpha=0.5)
    
    plt.xlabel('Recall (Sensitivity)', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve - Pneumonia Detection', fontsize=14)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    
    # Save the plot
    output_path = os.path.join(output_dir, "precision_recall_curve.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nPrecision-Recall curve saved to: {output_path}")
    
    plt.show()
    
    return ap_score, optimal_threshold, optimal_precision, optimal_recall


if __name__ == "__main__":
    ap_score, threshold, precision, recall = generate_precision_recall_curve()
    print(f"\n{'='*50}")
    print(f"Summary:")
    print(f"  Average Precision: {ap_score:.4f}")
    print(f"  Optimal Threshold: {threshold:.3f}")
    print(f"  Precision at Optimal: {precision:.4f}")
    print(f"  Recall at Optimal: {recall:.4f}")
    print(f"{'='*50}")