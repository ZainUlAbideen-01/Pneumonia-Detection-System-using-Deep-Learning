import matplotlib.pyplot as plt
import os
from dataset_loader import get_dataloaders


def generate_dataset_split_pie_chart(data_dir="chest_xray_split", output_dir="graphs"):
    """
    Generate a pie chart showing the dataset split (Train/Val/Test).
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    print("Loading dataset information...")
    
    # Get dataloaders to count samples
    train_loader, val_loader, test_loader = get_dataloaders(data_dir=data_dir, batch_size=32)
    
    # Count samples in each split
    train_size = len(train_loader.dataset)
    val_size = len(val_loader.dataset)
    test_size = len(test_loader.dataset)
    total_size = train_size + val_size + test_size
    
    # Calculate percentages
    train_pct = (train_size / total_size) * 100
    val_pct = (val_size / total_size) * 100
    test_pct = (test_size / total_size) * 100
    
    print(f"\nDataset Split:")
    print(f"  Train: {train_size} images ({train_pct:.1f}%)")
    print(f"  Validation: {val_size} images ({val_pct:.1f}%)")
    print(f"  Test: {test_size} images ({test_pct:.1f}%)")
    print(f"  Total: {total_size} images")
    
    # Data for pie chart
    sizes = [train_size, val_size, test_size]
    labels = [f'Train\n{train_size} images\n({train_pct:.1f}%)',
              f'Validation\n{val_size} images\n({val_pct:.1f}%)',
              f'Test\n{test_size} images\n({test_pct:.1f}%)']
    colors = ['#3498db', '#e74c3c', '#2ecc71']  # Blue, Red, Green
    explode = (0.05, 0.05, 0.05)  # Slightly separate all slices
    
    # Create pie chart
    plt.figure(figsize=(10, 8))
    wedges, texts, autotexts = plt.pie(sizes, 
                                        labels=labels,
                                        colors=colors,
                                        autopct='',
                                        startangle=90,
                                        explode=explode,
                                        textprops={'fontsize': 11, 'weight': 'bold'})
    
    # Equal aspect ratio ensures that pie is drawn as a circle
    plt.axis('equal')
    
    # Title
    plt.title('Dataset Split Distribution\nChest X-Ray Pneumonia Detection', 
              fontsize=16, weight='bold', pad=20)
    
    # Add a legend with ratio information
    legend_labels = [f'Train: 70%', f'Validation: 15%', f'Test: 15%']
    plt.legend(legend_labels, loc='upper left', bbox_to_anchor=(0.85, 1), 
               fontsize=11, frameon=True, shadow=True)
    
    # Save the plot
    output_path = os.path.join(output_dir, "dataset_split_pie_chart.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\nDataset split pie chart saved to: {output_path}")
    
    plt.show()
    
    return train_size, val_size, test_size


def generate_class_distribution_charts(data_dir="chest_xray_split", output_dir="graphs"):
    """
    Generate pie charts showing class distribution (NORMAL vs PNEUMONIA) for each split.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\nLoading class distribution information...")
    
    # Get dataloaders
    train_loader, val_loader, test_loader = get_dataloaders(data_dir=data_dir, batch_size=32)
    
    # Get class counts for each split
    splits = {
        'Train': train_loader.dataset,
        'Validation': val_loader.dataset,
        'Test': test_loader.dataset
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = ['#95a5a6', '#e67e22']  # Gray for NORMAL, Orange for PNEUMONIA
    
    for idx, (split_name, dataset) in enumerate(splits.items()):
        # Count classes
        class_counts = {}
        for _, label in dataset:
            class_name = dataset.classes[label]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        normal_count = class_counts.get('NORMAL', 0)
        pneumonia_count = class_counts.get('PNEUMONIA', 0)
        total = normal_count + pneumonia_count
        
        normal_pct = (normal_count / total) * 100
        pneumonia_pct = (pneumonia_count / total) * 100
        
        print(f"\n{split_name} Set:")
        print(f"  NORMAL: {normal_count} ({normal_pct:.1f}%)")
        print(f"  PNEUMONIA: {pneumonia_count} ({pneumonia_pct:.1f}%)")
        
        # Create pie chart
        sizes = [normal_count, pneumonia_count]
        labels = [f'NORMAL\n{normal_count}\n({normal_pct:.1f}%)',
                  f'PNEUMONIA\n{pneumonia_count}\n({pneumonia_pct:.1f}%)']
        
        wedges, texts, autotexts = axes[idx].pie(sizes,
                                                   labels=labels,
                                                   colors=colors,
                                                   autopct='',
                                                   startangle=90,
                                                   textprops={'fontsize': 10, 'weight': 'bold'})
        
        axes[idx].set_title(f'{split_name} Set\n({total} images)', 
                           fontsize=12, weight='bold', pad=10)
    
    plt.suptitle('Class Distribution Across Splits\nNORMAL vs PNEUMONIA', 
                 fontsize=16, weight='bold', y=1.02)
    
    plt.tight_layout()
    
    # Save the plot
    output_path = os.path.join(output_dir, "class_distribution_charts.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\nClass distribution charts saved to: {output_path}")
    
    plt.show()


if __name__ == "__main__":
    print("="*60)
    print("Generating Dataset Visualizations")
    print("="*60)
    
    # Generate split pie chart
    train_size, val_size, test_size = generate_dataset_split_pie_chart()
    
    # Generate class distribution charts
    generate_class_distribution_charts()
    
    print("\n" + "="*60)
    print("All charts generated successfully!")
    print("="*60)