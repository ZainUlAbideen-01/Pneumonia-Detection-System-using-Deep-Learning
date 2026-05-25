import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from dataset_loader import get_dataloaders
from model import PneumoniaNet
import os


def generate_f1_confidence_curve(model_path="best_model.pth", data_dir="chest_xray_split", output_dir="graphs"):
    """
    Generate F1-Confidence curve showing F1 score at different confidence thresholds.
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

    # Generate F1 scores for different confidence thresholds
    thresholds = np.linspace(0, 1, 100)
    f1_scores = []
    
    print("Computing F1 scores across thresholds...")
    for threshold in thresholds:
        # Predict based on threshold
        predictions = (all_probs >= threshold).astype(int)
        
        # Calculate F1 score
        f1 = f1_score(all_labels, predictions, zero_division=0)
        f1_scores.append(f1)

    f1_scores = np.array(f1_scores)
    
    # Find optimal threshold
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    optimal_f1 = f1_scores[optimal_idx]
    
    print(f"\nOptimal Threshold: {optimal_threshold:.3f}")
    print(f"Maximum F1 Score: {optimal_f1:.4f}")

    # Plot F1-Confidence curve
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, f1_scores, linewidth=2, label='F1 Score')
    plt.axvline(x=optimal_threshold, color='r', linestyle='--', 
                label=f'Optimal Threshold = {optimal_threshold:.3f}')
    plt.axhline(y=optimal_f1, color='g', linestyle='--', alpha=0.5,
                label=f'Max F1 = {optimal_f1:.4f}')
    
    plt.xlabel('Confidence Threshold', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.title('F1 Score vs Confidence Threshold - Pneumonia Detection', fontsize=14)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    # Save the plot
    output_path = os.path.join(output_dir, "f1_confidence_curve.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nF1-Confidence curve saved to: {output_path}")
    
    plt.show()
    
    return optimal_threshold, optimal_f1


if __name__ == "__main__":
    optimal_threshold, optimal_f1 = generate_f1_confidence_curve()
    print(f"\nSummary:")
    print(f"  Best Threshold: {optimal_threshold:.3f}")
    print(f"  Best F1 Score: {optimal_f1:.4f}")