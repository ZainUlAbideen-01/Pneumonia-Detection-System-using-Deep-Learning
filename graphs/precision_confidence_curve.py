import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score
from dataset_loader import get_dataloaders
from model import PneumoniaNet
import os


def generate_precision_confidence_curve(model_path="best_model.pth", data_dir="chest_xray_split", output_dir="graphs"):
    """
    Generate Precision-Confidence curve showing precision at different confidence thresholds.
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

    # Generate precision scores for different confidence thresholds
    thresholds = np.linspace(0, 1, 100)
    precision_scores = []
    sample_counts = []
    
    print("Computing precision across thresholds...")
    for threshold in thresholds:
        # Predict based on threshold
        predictions = (all_probs >= threshold).astype(int)
        
        # Count how many samples are predicted as positive
        positive_predictions = np.sum(predictions)
        sample_counts.append(positive_predictions)
        
        # Calculate precision (handle case where no positive predictions)
        if positive_predictions > 0:
            precision = precision_score(all_labels, predictions, zero_division=0)
        else:
            precision = 0
        
        precision_scores.append(precision)

    precision_scores = np.array(precision_scores)
    sample_counts = np.array(sample_counts)
    
    # Find threshold with best precision (while keeping reasonable sample size)
    # Consider thresholds where at least 10% of samples are predicted positive
    min_samples = len(all_labels) * 0.1
    valid_indices = sample_counts >= min_samples
    
    if valid_indices.any():
        valid_precisions = precision_scores[valid_indices]
        valid_thresholds = thresholds[valid_indices]
        optimal_idx = np.argmax(valid_precisions)
        optimal_threshold = valid_thresholds[optimal_idx]
        optimal_precision = valid_precisions[optimal_idx]
    else:
        optimal_idx = np.argmax(precision_scores)
        optimal_threshold = thresholds[optimal_idx]
        optimal_precision = precision_scores[optimal_idx]
    
    print(f"\nOptimal Threshold: {optimal_threshold:.3f}")
    print(f"Maximum Precision: {optimal_precision:.4f}")

    # Plot Precision-Confidence curve
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot precision
    color = 'tab:blue'
    ax1.set_xlabel('Confidence Threshold', fontsize=12)
    ax1.set_ylabel('Precision', fontsize=12, color=color)
    ax1.plot(thresholds, precision_scores, linewidth=2, color=color, label='Precision')
    ax1.axvline(x=optimal_threshold, color='r', linestyle='--', 
                label=f'Optimal Threshold = {optimal_threshold:.3f}')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.3)
    
    # Plot sample count on secondary y-axis
    ax2 = ax1.twinx()
    color = 'tab:orange'
    ax2.set_ylabel('Number of Positive Predictions', fontsize=12, color=color)
    ax2.plot(thresholds, sample_counts, linewidth=2, color=color, alpha=0.5, 
             linestyle=':', label='Sample Count')
    ax2.tick_params(axis='y', labelcolor=color)
    
    # Title and legend
    plt.title('Precision vs Confidence Threshold - Pneumonia Detection', fontsize=14)
    
    # Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=10)
    
    # Save the plot
    output_path = os.path.join(output_dir, "precision_confidence_curve.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nPrecision-Confidence curve saved to: {output_path}")
    
    plt.show()
    
    return optimal_threshold, optimal_precision


if __name__ == "__main__":
    optimal_threshold, optimal_precision = generate_precision_confidence_curve()
    print(f"\nSummary:")
    print(f"  Best Threshold: {optimal_threshold:.3f}")
    print(f"  Best Precision: {optimal_precision:.4f}")