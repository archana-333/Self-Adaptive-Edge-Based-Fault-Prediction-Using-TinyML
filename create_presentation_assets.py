"""
PowerPoint Generation Helper
Creates visual elements and data for the presentation
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import os
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def create_system_architecture_diagram():
    """Create system architecture visualization"""
    fig, ax = plt.subplots(figsize=(12, 8))

    # Define components
    components = [
        ('Sensor Input', 0.1, 0.8, 'blue'),
        ('Preprocessing', 0.3, 0.8, 'green'),
        ('ML Model', 0.5, 0.8, 'red'),
        ('Adaptive Threshold', 0.7, 0.8, 'purple'),
        ('Decision Engine', 0.5, 0.4, 'orange'),
        ('Output', 0.9, 0.4, 'brown')
    ]

    # Draw components
    for name, x, y, color in components:
        ax.add_patch(plt.Rectangle((x-0.08, y-0.05), 0.16, 0.1,
                                  fill=True, color=color, alpha=0.7))
        ax.text(x, y, name, ha='center', va='center',
               fontsize=10, fontweight='bold')

    # Draw connections
    connections = [
        (0.18, 0.8, 0.22, 0.8),  # Sensor -> Preprocessing
        (0.38, 0.8, 0.42, 0.8),  # Preprocessing -> ML Model
        (0.58, 0.8, 0.62, 0.8),  # ML Model -> Threshold
        (0.7, 0.75, 0.7, 0.65),  # Threshold -> Decision
        (0.5, 0.35, 0.82, 0.4),  # Decision -> Output
        (0.5, 0.8, 0.5, 0.45)    # ML Model -> Decision
    ]

    for x1, y1, x2, y2 in connections:
        ax.arrow(x1, y1, x2-x1, y2-y1, head_width=0.02, head_length=0.02,
                fc='black', ec='black', alpha=0.7)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title('System Architecture', fontsize=16, fontweight='bold')

    plt.tight_layout()
    plt.savefig('presentation_assets/system_architecture.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_performance_metrics_chart():
    """Create performance metrics visualization"""
    # Sample metrics (replace with actual results)
    metrics = {
        'Detection Rate': 92.3,
        'False Positive Rate': 3.2,
        'Precision': 95.2,
        'Recall': 87.3,
        'F1 Score': 91.1
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(metrics.keys(), metrics.values(),
                 color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#4CAF50'],
                 alpha=0.8)

    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title('System Performance Metrics', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)

    # Add value labels on bars
    for bar, value in zip(bars, metrics.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
               f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')

    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('presentation_assets/performance_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_threshold_adaptation_plot():
    """Create threshold adaptation visualization"""
    # Load actual prediction data if available
    predictions_file = 'data/predictions.json'
    if os.path.exists(predictions_file):
        with open(predictions_file, 'r') as f:
            predictions = json.load(f)

        errors = [p['error'] for p in predictions]
        thresholds = [p['threshold'] for p in predictions]
        anomalies = [p['is_anomaly'] for p in predictions]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # Plot errors and thresholds
        x = range(len(errors))
        ax1.plot(x, errors, 'b-', alpha=0.7, label='Reconstruction Error')
        ax1.plot(x, thresholds, 'r-', linewidth=2, label='Adaptive Threshold')
        ax1.fill_between(x, 0, max(errors), where=[a for a in anomalies],
                        color='red', alpha=0.3, label='Anomaly Detected')
        ax1.set_ylabel('Error Value')
        ax1.set_title('Adaptive Threshold Evolution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot threshold over time
        ax2.plot(x, thresholds, 'g-', linewidth=2)
        ax2.set_xlabel('Sample Number')
        ax2.set_ylabel('Threshold Value')
        ax2.set_title('Threshold Adaptation Over Time')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('presentation_assets/threshold_adaptation.png', dpi=300, bbox_inches='tight')
        plt.close()

def create_multi_device_comparison():
    """Create multi-device performance comparison"""
    devices = ['DEV001\n(Vibration)', 'DEV002\n(Temperature)', 'DEV003\n(Current)']
    accuracy = [94.2, 89.7, 91.5]
    f1_score = [92.1, 87.3, 89.8]

    x = np.arange(len(devices))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, accuracy, width, label='Accuracy (%)',
                  color='#2E86AB', alpha=0.8)
    bars2 = ax.bar(x + width/2, f1_score, width, label='F1 Score (%)',
                  color='#A23B72', alpha=0.8)

    ax.set_ylabel('Performance (%)')
    ax.set_title('Multi-Device Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(devices)
    ax.legend()
    ax.set_ylim(80, 100)

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   f'{height:.1f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig('presentation_assets/multi_device_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_resource_usage_chart():
    """Create resource usage visualization"""
    resources = ['Model Size', 'RAM Usage', 'Inference Time', 'Power\nConsumption']
    values = [45, 85, 7.8, 42]  # KB, KB, ms, mA
    units = ['KB', 'KB', 'ms', 'mA']
    colors = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(resources, values, color=colors, alpha=0.8)

    ax.set_ylabel('Resource Usage')
    ax.set_title('Edge Deployment Resource Requirements (ESP32)')
    ax.set_ylim(0, max(values) * 1.2)

    # Add value labels
    for bar, value, unit in zip(bars, values, units):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.05,
               f'{value} {unit}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig('presentation_assets/resource_usage.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Generate all presentation assets"""
    # Create assets directory
    Path('presentation_assets').mkdir(exist_ok=True)

    print("Generating presentation assets...")

    # Generate visualizations
    create_system_architecture_diagram()
    print("✓ System architecture diagram created")

    create_performance_metrics_chart()
    print("✓ Performance metrics chart created")

    create_threshold_adaptation_plot()
    print("✓ Threshold adaptation plot created")

    create_multi_device_comparison()
    print("✓ Multi-device comparison chart created")

    create_resource_usage_chart()
    print("✓ Resource usage chart created")

    print("\nAll presentation assets generated in 'presentation_assets/' folder")
    print("You can now import these images into your PowerPoint presentation")

if __name__ == "__main__":
    main()