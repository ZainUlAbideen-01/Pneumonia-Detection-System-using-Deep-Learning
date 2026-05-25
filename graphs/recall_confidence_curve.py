import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import recall_score
from dataset_loader import get_dataloaders
from model import PneumoniaNet
import os


def generate_recall_confidence_curve(model_path="best_model.pth", data_dir="chest_xray_split", output_dir="graphs"):
    """
    Generate Recall-Confidence curve showing recall (sensitivity) at different confidence thresholds.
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

    # Count total actual positive cases
    total_positives = np.sum(all_labels == 1)
    
    # Generate recall scores for different confidence thresholds
    thresholds = np.linspace(0, 1, 100)
    recall_scores = []
    detected_counts = []
    
    print("Computing recall across thresholds...")
    for threshold in thresholds:
        # Predict based on threshold
        predictions = (all_probs >= threshold).astype(int)
        
        # Count how many actual positive cases were detected
        detected = np.sum((predictions == 1) & (all_labels == 1))
        detected_counts.append(detected)
        
        # Calculate recall (sensitivity)
        recall = recall_score(all_labels, predictions, zero_division=0)
        recall_scores.append(recall)

    recall_scores = np.array(recall_scores)
    detected_counts = np.array(detected_counts)
    
    # Find threshold that maintains high recall (e.g., >95%)
    high_recall_threshold = 0.95
    high_recall_indices = recall_scores >= high_recall_threshold
    
    if high_recall_indices.any():
        # Find highest threshold that still maintains high recall
        optimal_threshold = thresholds[high_recall_indices][-1]
        optimal_recall = recall_scores[high_recall_indices][-1]
        print(f"\nThreshold for {high_recall_threshold*100:.0f}% recall: {optimal_threshold:.3f}")
    else:
        # Otherwise just pick the threshold with maximum recall
        optimal_idx = np.argmax(recall_scores)
        optimal_threshold = thresholds[optimal_idx]
        optimal_recall = recall_scores[optimal_idx]
    
    print(f"Optimal Threshold: {optimal_threshold:.3f}")
    print(f"Recall at this threshold: {optimal_recall:.4f}")

    # Plot Recall-Confidence curve
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot recall
    color = 'tab:green'
    ax1.set_xlabel('Confidence Threshold', fontsize=12)
    ax1.set_ylabel('Recall (Sensitivity)', fontsize=12, color=color)
    ax1.plot(thresholds, recall_scores, linewidth=2, color=color, label='Recall')
    ax1.axvline(x=optimal_threshold, color='r', linestyle='--', 
                label=f'Optimal Threshold = {optimal_threshold:.3f}')
    ax1.axhline(y=high_recall_threshold, color='orange', linestyle=':', alpha=0.5,
                label=f'{high_recall_threshold*100:.0f}% Recall Target')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.3)
    
    # Plot detected cases on secondary y-axis
    ax2 = ax1.twinx()
    color = 'tab:purple'
    ax2.set_ylabel('Pneumonia Cases Detected', fontsize=12, color=color)
    ax2.plot(thresholds, detected_counts, linewidth=2, color=color, alpha=0.5, 
             linestyle=':', label=f'Cases Detected (of {total_positives})')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.set_ylim(0, total_positives * 1.1)
    
    # Title and legend
    plt.title('Recall vs Confidence Threshold - Pneumonia Detection', fontsize=14)
    
    # Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=10)
    
    # Save the plot
    output_path = os.path.join(output_dir, "recall_confidence_curve.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nRecall-Confidence curve saved to: {output_path}")
    
    plt.show()
    
    return optimal_threshold, optimal_recall


if __name__ == "__main__":
    optimal_threshold, optimal_recall = generate_recall_confidence_curve()
    print(f"\nSummary:")
    print(f"  Best Threshold: {optimal_threshold:.3f}")
    print(f"  Recall: {optimal_recall:.4f}")
    print(f"  (Recall = Sensitivity = True Positive Rate)")