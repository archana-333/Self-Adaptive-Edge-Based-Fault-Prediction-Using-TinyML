"""
Experimental Evaluation Module
Compares three threshold methods:
1. Static threshold (fixed threshold based on training data)
2. Adaptive threshold v1 (simple mean + k*std)
3. Adaptive threshold v2 (EMA-based with time-decay weighting)

Metrics computed:
- Accuracy, Precision, Recall, F1-Score
- False Positive Rate, False Negative Rate
- Detection Rate, False Alarm Rate
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
import time

# Import project modules
from simulate_data import SensorDataSimulator
from train_autoencoder import AutoencoderModel
from adaptive_threshold import AdaptiveThreshold


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    method_name: str
    
    # Core metrics
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    
    # Error metrics
    false_positive_rate: float
    false_negative_rate: float
    true_positive_rate: float
    true_negative_rate: float
    
    # Detection metrics
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    
    # Additional
    total_samples: int
    anomaly_rate: float
    avg_threshold: float
    threshold_std: float
    
    def to_dict(self) -> dict:
        return {
            'method_name': self.method_name,
            'accuracy': self.accuracy,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score,
            'fpr': self.false_positive_rate,
            'fnr': self.false_negative_rate,
            'tpr': self.true_positive_rate,
            'tnr': self.true_negative_rate,
            'tp': self.true_positives,
            'fp': self.false_positives,
            'tn': self.true_negatives,
            'fn': self.false_negatives,
            'total_samples': self.total_samples,
            'anomaly_rate': self.anomaly_rate,
            'avg_threshold': self.avg_threshold,
            'threshold_std': self.threshold_std
        }


# =============================================================================
# Threshold Implementations
# =============================================================================

class StaticThreshold:
    """
    Static threshold method (baseline).
    
    Uses fixed threshold computed from training data.
    """
    
    def __init__(self, threshold: float):
        self.threshold = threshold
        self.threshold_history = []
    
    def detect(self, error: float) -> bool:
        self.threshold_history.append(self.threshold)
        return error > self.threshold
    
    def compute_metrics(
        self, 
        errors: np.ndarray, 
        true_labels: np.ndarray
    ) -> EvaluationMetrics:
        """Compute evaluation metrics."""
        predictions = np.array([self.detect(e) for e in errors])
        
        return self._compute_metrics_array(predictions, true_labels, errors)
    
    def _compute_metrics_array(
        self, 
        predictions: np.ndarray, 
        true_labels: np.ndarray,
        errors: np.ndarray
    ) -> EvaluationMetrics:
        """Compute metrics from prediction arrays."""
        tp = np.sum((predictions == 1) & (true_labels == 1))
        fp = np.sum((predictions == 1) & (true_labels == 0))
        tn = np.sum((predictions == 0) & (true_labels == 0))
        fn = np.sum((predictions == 0) & (true_labels == 1))
        
        total = tp + fp + tn + fn
        actual_anomalies = tp + fn
        actual_normal = tn + fp
        
        accuracy = (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        fpr = fp / actual_normal if actual_normal > 0 else 0
        fnr = fn / actual_anomalies if actual_anomalies > 0 else 0
        tpr = recall  # Same as recall
        tnr = tn / actual_normal if actual_normal > 0 else 0
        
        return EvaluationMetrics(
            method_name="Static Threshold",
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            false_positive_rate=fpr,
            false_negative_rate=fnr,
            true_positive_rate=tpr,
            true_negative_rate=tnr,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            total_samples=total,
            anomaly_rate=actual_anomalies / total if total > 0 else 0,
            avg_threshold=self.threshold,
            threshold_std=0.0
        )


class AdaptiveThresholdV1:
    """
    Adaptive threshold v1 (simple moving average).
    
    Uses: threshold = mean(errors) + k * std(errors)
    """
    
    def __init__(self, window_size: int = 50, k: float = 3.0):
        self.window_size = window_size
        self.k = k
        self.error_window = []
        self.threshold_history = []
        self.current_threshold = 0.0
    
    def detect(self, error: float) -> bool:
        self.error_window.append(error)
        
        # Keep window size
        if len(self.error_window) > self.window_size:
            self.error_window.pop(0)
        
        # Compute threshold
        if len(self.error_window) >= 10:
            mean = np.mean(self.error_window)
            std = np.std(self.error_window)
            self.current_threshold = mean + self.k * std
        
        self.threshold_history.append(self.current_threshold)
        return error > self.current_threshold
    
    def compute_metrics(
        self, 
        errors: np.ndarray, 
        true_labels: np.ndarray
    ) -> EvaluationMetrics:
        """Compute evaluation metrics."""
        predictions = np.array([self.detect(e) for e in errors])
        
        tp = np.sum((predictions == 1) & (true_labels == 1))
        fp = np.sum((predictions == 1) & (true_labels == 0))
        tn = np.sum((predictions == 0) & (true_labels == 0))
        fn = np.sum((predictions == 0) & (true_labels == 1))
        
        total = tp + fp + tn + fn
        actual_anomalies = tp + fn
        actual_normal = tn + fp
        
        accuracy = (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        fpr = fp / actual_normal if actual_normal > 0 else 0
        fnr = fn / actual_anomalies if actual_anomalies > 0 else 0
        tpr = recall
        tnr = tn / actual_normal if actual_normal > 0 else 0
        
        return EvaluationMetrics(
            method_name="Adaptive V1 (Simple)",
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            false_positive_rate=fpr,
            false_negative_rate=fnr,
            true_positive_rate=tpr,
            true_negative_rate=tnr,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            total_samples=total,
            anomaly_rate=actual_anomalies / total if total > 0 else 0,
            avg_threshold=np.mean(self.threshold_history) if self.threshold_history else 0,
            threshold_std=np.std(self.threshold_history) if self.threshold_history else 0
        )


# =============================================================================
# Evaluation Engine
# =============================================================================

class ThresholdEvaluator:
    """Main evaluation engine for comparing threshold methods."""
    
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        self.simulator = SensorDataSimulator(seed=random_seed)
        self.autoencoder = None
        self.errors = None
        self.labels = None
        self.metrics_results: Dict[str, EvaluationMetrics] = {}
    
    def generate_data(
        self, 
        n_samples: int = 2000,
        anomaly_ratio: float = 0.1
    ):
        """Generate test dataset."""
        print("Generating test data...")
        X, y = self.simulator.generate_dataset(
            n_samples=n_samples,
            anomaly_ratio=anomaly_ratio
        )
        self.labels = y
        
        # Train autoencoder on normal data only
        print("Training autoencoder...")
        normal_mask = y == 0
        X_normal = X[normal_mask]
        
        self.autoencoder = AutoencoderModel(
            input_dim=3,
            encoding_dim=2,
            hidden_dims=[32, 16]
        )
        self.autoencoder.build_model()
        self.autoencoder.train(X_normal, epochs=50, batch_size=32, verbose=0)
        
        # Compute errors
        print("Computing reconstruction errors...")
        self.errors = self.autoencoder.compute_reconstruction_error(X)
        
        print(f"  Generated {n_samples} samples with {anomaly_ratio:.0%} anomaly rate")
        print(f"  Error range: [{self.errors.min():.6f}, {self.errors.max():.6f}]")
    
    def evaluate_static_threshold(self) -> EvaluationMetrics:
        """Evaluate static threshold method."""
        # Compute threshold from training data (mean + 3*std)
        threshold = np.mean(self.errors) + 3.0 * np.std(self.errors)
        
        method = StaticThreshold(threshold=threshold)
        metrics = method.compute_metrics(self.errors, self.labels)
        
        self.metrics_results['Static'] = metrics
        return metrics
    
    def evaluate_adaptive_v1(self) -> EvaluationMetrics:
        """Evaluate adaptive threshold v1."""
        method = AdaptiveThresholdV1(window_size=50, k=3.0)
        metrics = method.compute_metrics(self.errors, self.labels)
        
        self.metrics_results['Adaptive V1'] = metrics
        return metrics
    
    def evaluate_adaptive_v2(self) -> EvaluationMetrics:
        """Evaluate adaptive threshold v2 (EMA-based)."""
        method = AdaptiveThreshold(
            window_size=100,
            sensitivity_k=3.0,
            ema_alpha=0.3,
            decay_lambda=0.05,
            dynamic_window=True
        )
        
        # Run detection
        predictions = []
        for error in self.errors:
            is_anomaly = method.detect(error)
            predictions.append(1 if is_anomaly else 0)
        
        predictions = np.array(predictions)
        
        # Compute metrics
        tp = np.sum((predictions == 1) & (self.labels == 1))
        fp = np.sum((predictions == 1) & (self.labels == 0))
        tn = np.sum((predictions == 0) & (self.labels == 0))
        fn = np.sum((predictions == 0) & (self.labels == 1))
        
        total = tp + fp + tn + fn
        actual_anomalies = tp + fn
        actual_normal = tn + fp
        
        accuracy = (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        fpr = fp / actual_normal if actual_normal > 0 else 0
        fnr = fn / actual_anomalies if actual_anomalies > 0 else 0
        tpr = recall
        tnr = tn / actual_normal if actual_normal > 0 else 0
        
        metrics = EvaluationMetrics(
            method_name="Adaptive V2 (EMA)",
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            false_positive_rate=fpr,
            false_negative_rate=fnr,
            true_positive_rate=tpr,
            true_negative_rate=tnr,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            total_samples=total,
            anomaly_rate=actual_anomalies / total if total > 0 else 0,
            avg_threshold=np.mean(method.threshold_history) if method.threshold_history else 0,
            threshold_std=np.std(method.threshold_history) if method.threshold_history else 0
        )
        
        self.metrics_results['Adaptive V2'] = metrics
        return metrics
    
    def run_evaluation(self) -> Dict[str, EvaluationMetrics]:
        """Run complete evaluation."""
        print("\n" + "=" * 70)
        print("  Threshold Method Evaluation")
        print("=" * 70)
        
        # Generate data
        self.generate_data(n_samples=2000, anomaly_ratio=0.1)
        
        # Evaluate each method
        print("\n1. Evaluating Static Threshold...")
        self.evaluate_static_threshold()
        
        print("2. Evaluating Adaptive V1 (Simple)...")
        self.evaluate_adaptive_v1()
        
        print("3. Evaluating Adaptive V2 (EMA)...")
        self.evaluate_adaptive_v2()
        
        # Print results
        self._print_results()
        
        return self.metrics_results
    
    def _print_results(self):
        """Print evaluation results."""
        print("\n" + "=" * 70)
        print("  Evaluation Results")
        print("=" * 70)
        
        # Header
        print(f"\n{'Method':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
        print("-" * 70)
        
        for name, metrics in self.metrics_results.items():
            print(f"{name:<20} {metrics.accuracy:<10.2%} {metrics.precision:<10.2%} "
                  f"{metrics.recall:<10.2%} {metrics.f1_score:<10.2%}")
        
        # Error rates
        print("\n" + "-" * 70)
        print(f"{'Method':<20} {'FPR':<10} {'FNR':<10} {'TPR':<10} {'TNR':<10}")
        print("-" * 70)
        
        for name, metrics in self.metrics_results.items():
            print(f"{name:<20} {metrics.false_positive_rate:<10.2%} {metrics.false_negative_rate:<10.2%} "
                  f"{metrics.true_positive_rate:<10.2%} {metrics.true_negative_rate:<10.2%}")
        
        # Detection counts
        print("\n" + "-" * 70)
        print(f"{'Method':<20} {'TP':<8} {'FP':<8} {'TN':<8} {'FN':<8}")
        print("-" * 70)
        
        for name, metrics in self.metrics_results.items():
            print(f"{name:<20} {metrics.true_positives:<8} {metrics.false_positives:<8} "
                  f"{metrics.true_negatives:<8} {metrics.false_negatives:<8}")
    
    def plot_comparison(self, save_path: Optional[str] = None):
        """Create comparison visualizations."""
        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig = plt.figure(figsize=(16, 12))
        
        # Color palette
        colors = {'Static': '#e74c3c', 'Adaptive V1': '#3498db', 'Adaptive V2': '#2ecc71'}
        
        # 1. Bar chart - Core metrics
        ax1 = fig.add_subplot(2, 3, 1)
        metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1']
        x = np.arange(len(metrics_names))
        width = 0.25
        
        for i, (name, metrics) in enumerate(self.metrics_results.items()):
            values = [metrics.accuracy, metrics.precision, metrics.recall, metrics.f1_score]
            ax1.bar(x + i * width, values, width, label=name, color=colors[name])
        
        ax1.set_xlabel('Metric')
        ax1.set_ylabel('Score')
        ax1.set_title('Core Metrics Comparison')
        ax1.set_xticks(x + width)
        ax1.set_xticklabels(metrics_names)
        ax1.legend()
        ax1.set_ylim(0, 1.1)
        
        # 2. Bar chart - Error rates
        ax2 = fig.add_subplot(2, 3, 2)
        metrics_names = ['FPR', 'FNR']
        x = np.arange(len(metrics_names))
        
        for i, (name, metrics) in enumerate(self.metrics_results.items()):
            values = [metrics.false_positive_rate, metrics.false_negative_rate]
            ax2.bar(x + i * width, values, width, label=name, color=colors[name])
        
        ax2.set_xlabel('Error Type')
        ax2.set_ylabel('Rate')
        ax2.set_title('Error Rates Comparison')
        ax2.set_xticks(x + width)
        ax2.set_xticklabels(metrics_names)
        ax2.legend()
        
        # 3. Confusion matrix comparison
        ax3 = fig.add_subplot(2, 3, 3)
        
        # Create grouped data
        categories = ['TP', 'TN', 'FP', 'FN']
        method_names = list(self.metrics_results.keys())
        
        for i, (name, metrics) in enumerate(self.metrics_results.items()):
            values = [metrics.true_positives, metrics.true_negatives, 
                     metrics.false_positives, metrics.false_negatives]
            ax3.barh(np.arange(4) + i * 0.25, values, 0.25, label=name, color=colors[name])
        
        ax3.set_yticks(np.arange(4) + 0.25)
        ax3.set_yticklabels(categories)
        ax3.set_xlabel('Count')
        ax3.set_title('Detection Results')
        ax3.legend()
        
        # 4. Radar chart - Metrics profile
        ax4 = fig.add_subplot(2, 3, 4, projection='polar')
        
        categories = ['Accuracy', 'Precision', 'Recall', 'F1', 'TPR', 'TNR']
        num_vars = len(categories)
        
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]
        
        for name, metrics in self.metrics_results.items():
            values = [metrics.accuracy, metrics.precision, metrics.recall, 
                     metrics.f1_score, metrics.true_positive_rate, metrics.true_negative_rate]
            values += values[:1]
            ax4.plot(angles, values, 'o-', linewidth=2, label=name, color=colors[name])
            ax4.fill(angles, values, alpha=0.1, color=colors[name])
        
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(categories)
        ax4.set_ylim(0, 1)
        ax4.set_title('Metrics Profile')
        ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        # 5. Improvement chart
        ax5 = fig.add_subplot(2, 3, 5)
        
        # Calculate improvements
        static = self.metrics_results['Static']
        v1 = self.metrics_results['Adaptive V1']
        v2 = self.metrics_results['Adaptive V2']
        
        improvements = {
            'V1 vs Static': {
                'F1': (v1.f1_score - static.f1_score) / max(static.f1_score, 0.001) * 100,
                'FPR': (static.false_positive_rate - v1.false_positive_rate) / max(static.false_positive_rate, 0.001) * 100,
                'Recall': (v1.recall - static.recall) / max(static.recall, 0.001) * 100
            },
            'V2 vs Static': {
                'F1': (v2.f1_score - static.f1_score) / max(static.f1_score, 0.001) * 100,
                'FPR': (static.false_positive_rate - v2.false_positive_rate) / max(static.false_positive_rate, 0.001) * 100,
                'Recall': (v2.recall - static.recall) / max(static.recall, 0.001) * 100
            }
        }
        
        x = np.arange(3)
        width = 0.35
        
        bars1 = ax5.bar(x - width/2, list(improvements['V1 vs Static'].values()), 
                       width, label='V1 vs Static', color=colors['Adaptive V1'])
        bars2 = ax5.bar(x + width/2, list(improvements['V2 vs Static'].values()), 
                       width, label='V2 vs Static', color=colors['Adaptive V2'])
        
        ax5.set_ylabel('Improvement (%)')
        ax5.set_title('Improvement over Static Threshold')
        ax5.set_xticks(x)
        ax5.set_xticklabels(['F1 Score', 'FPR Reduction', 'Recall'])
        ax5.legend()
        ax5.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        # 6. Summary table
        ax6 = fig.add_subplot(2, 3, 6)
        ax6.axis('off')
        
        # Create summary text
        summary_text = "Evaluation Summary\n" + "=" * 40 + "\n\n"
        
        for name, metrics in self.metrics_results.items():
            summary_text += f"{name}:\n"
            summary_text += f"  Accuracy: {metrics.accuracy:.2%}\n"
            summary_text += f"  F1-Score: {metrics.f1_score:.2%}\n"
            summary_text += f"  FPR: {metrics.false_positive_rate:.2%}\n"
            summary_text += f"  FNR: {metrics.false_negative_rate:.2%}\n\n"
        
        # Best method
        best = max(self.metrics_results.items(), key=lambda x: x[1].f1_score)
        summary_text += "=" * 40 + "\n"
        summary_text += f"Best Method: {best[0]}\n"
        summary_text += f"F1-Score: {best[1].f1_score:.2%}"
        
        ax6.text(0.1, 0.5, summary_text, transform=ax6.transAxes, 
                fontsize=10, verticalalignment='top',
                fontfamily='monospace')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\nPlot saved to {save_path}")
        
        plt.show()
        
        return fig
    
    def save_results(self, filepath: str):
        """Save evaluation results to JSON."""
        results = {
            'timestamp': time.time(),
            'metrics': {name: metrics.to_dict() for name, metrics in self.metrics_results.items()}
        }
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved to {filepath}")


# =============================================================================
# Main
# =============================================================================

def main():
    """Run evaluation and generate plots."""
    print("\n" + "=" * 70)
    print("  Experimental Evaluation: Threshold Methods Comparison")
    print("=" * 70)
    
    # Create evaluator
    evaluator = ThresholdEvaluator(random_seed=42)
    
    # Run evaluation
    metrics = evaluator.run_evaluation()
    
    # Generate plots
    print("\nGenerating comparison plots...")
    evaluator.plot_comparison(save_path='data/threshold_comparison.png')
    
    # Save results
    evaluator.save_results('data/evaluation_results.json')
    
    print("\n" + "=" * 70)
    print("  Evaluation Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()