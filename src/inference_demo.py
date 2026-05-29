"""
End-to-End Inference Demo
Complete fault prediction system demonstration with real-time simulation.
"""

import numpy as np
import time
import json
from typing import List, Dict, Optional
import os

# Import project modules
from simulate_data import SensorDataSimulator
from train_autoencoder import AutoencoderModel
from adaptive_threshold import AdaptiveThreshold
from utils import min_max_normalize, moving_average_filter


class FaultPredictionSystem:
    """Complete fault prediction system integrating all components."""
    
    def __init__(
        self,
        input_dim: int = 3,
        encoding_dim: int = 2,
        window_size: int = 100,
        sensitivity_k: float = 3.0
    ):
        """
        Initialize the fault prediction system.
        
        Args:
            input_dim: Number of sensor inputs
            encoding_dim: Autoencoder encoding dimension
            window_size: Error window size for threshold
            sensitivity_k: Threshold sensitivity constant
        """
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.simulator = SensorDataSimulator()
        self.autoencoder = None
        self.threshold = AdaptiveThreshold(
            window_size=window_size,
            sensitivity_k=sensitivity_k
        )
        self.is_trained = False
        
        # Data normalization params
        self.data_min = None
        self.data_max = None
        
        # Logging
        self.prediction_history: List[Dict] = []
    
    def train(self, n_samples: int = 2000, epochs: int = 100):
        """
        Train the system on normal data.
        
        Args:
            n_samples: Number of training samples
            epochs: Training epochs
        """
        print("=" * 60)
        print("Training Fault Prediction System")
        print("=" * 60)
        
        # Generate normal training data
        print("\n1. Generating training data...")
        X, y = self.simulator.generate_dataset(
            n_samples=n_samples,
            anomaly_ratio=0.0  # Train only on normal data
        )
        
        # Normalize data
        print("2. Normalizing data...")
        X_normalized, (self.data_min, self.data_max) = min_max_normalize(X)
        
        # Apply noise filtering
        print("3. Applying noise filter...")
        X_filtered = moving_average_filter(X_normalized, window_size=3)
        
        # Train autoencoder
        print("4. Training autoencoder...")
        self.autoencoder = AutoencoderModel(
            input_dim=self.input_dim,
            encoding_dim=self.encoding_dim,
            hidden_dims=[64, 32],
            learning_rate=0.001
        )
        self.autoencoder.build_model()
        self.autoencoder.train(
            X_filtered,
            validation_split=0.2,
            epochs=epochs,
            batch_size=32,
            verbose=1
        )
        
        # Initialize threshold with training errors
        print("5. Computing initial threshold...")
        train_errors = self.autoencoder.compute_reconstruction_error(X_filtered)
        for error in train_errors:
            self.threshold.update(error)
        
        self.is_trained = True
        print("\n✓ Training complete!")
        print(f"   Initial threshold: {self.threshold.current_threshold:.6f}")
    
    def predict(self, sensor_data: np.ndarray) -> Dict:
        """
        Make a single prediction.
        
        Args:
            sensor_data: Raw sensor data (3 features)
            
        Returns:
            Dictionary with prediction results
        """
        if not self.is_trained:
            raise ValueError("System not trained. Call train() first.")
        
        # Preprocess
        data = sensor_data.copy()
        
        # Normalize
        data_range = self.data_max - self.data_min
        data_range[data_range == 0] = 1
        normalized = (data - self.data_min) / data_range
        
        # Filter
        filtered = moving_average_filter(normalized.reshape(1, -1), window_size=3)
        
        # Reconstruct
        reconstructed = self.autoencoder.predict(filtered)[0]
        
        # Compute error
        error = np.mean(np.square(filtered.flatten() - reconstructed))
        
        # Get threshold status
        status = self.threshold.get_status(error)
        
        # Build result
        result = {
            'timestamp': time.time(),
            'sensor_data': [float(x) for x in sensor_data.tolist()],
            'error': float(error),
            'threshold': float(status['threshold']),
            'is_anomaly': bool(status['is_anomaly']),
            'mean_error': float(status['mean_error']),
            'std_error': float(status['std_error'])
        }
        
        self.prediction_history.append(result)
        
        return result
    
    def run_realtime_simulation(
        self,
        n_samples: int = 100,
        anomaly_ratio: float = 0.1,
        delay: float = 0.1
    ):
        """
        Run real-time simulation.
        
        Args:
            n_samples: Number of samples to process
            anomaly_ratio: Ratio of anomalies to inject
            delay: Delay between samples (seconds)
        """
        print("\n" + "=" * 60)
        print("Real-Time Simulation")
        print("=" * 60)
        
        # Generate test data
        X_test, y_test = self.simulator.generate_dataset(
            n_samples=n_samples,
            anomaly_ratio=anomaly_ratio
        )
        
        # Process each sample
        print(f"\nProcessing {n_samples} samples...")
        print("-" * 60)
        print(f"{'Idx':<6} {'Error':<12} {'Threshold':<12} {'Status':<15} {'Actual':<8}")
        print("-" * 60)
        
        tp = fp = tn = fn = 0
        
        for i in range(n_samples):
            result = self.predict(X_test[i])
            
            # Track metrics
            if result['is_anomaly'] and y_test[i] == 1:
                tp += 1
            elif result['is_anomaly'] and y_test[i] == 0:
                fp += 1
            elif not result['is_anomaly'] and y_test[i] == 0:
                tn += 1
            else:
                fn += 1
            
            # Print status (sample every 10 or on anomaly)
            if i % 10 == 0 or result['is_anomaly']:
                status_str = "⚠ ANOMALY" if result['is_anomaly'] else "✓ Normal"
                actual_str = "Anomaly" if y_test[i] == 1 else "Normal"
                print(f"{i:<6} {result['error']:<12.6f} {result['threshold']:<12.6f} "
                      f"{status_str:<15} {actual_str:<8}")
            
            time.sleep(delay)
        
        # Summary
        print("-" * 60)
        print("\nResults Summary:")
        print(f"  True Positives:  {tp}")
        print(f"  False Positives: {fp}")
        print(f"  True Negatives:  {tn}")
        print(f"  False Negatives: {fn}")
        
        if tp + fp > 0:
            precision = tp / (tp + fp)
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            print(f"\n  Precision: {precision:.2%}")
            print(f"  Recall:    {recall:.2%}")
            print(f"  F1 Score:  {f1:.2%}")
        
        # Final threshold
        stats = self.threshold.get_statistics()
        print(f"\n  Final threshold: {stats['final_threshold']:.6f}")
        print(f"  Mean error:     {stats['final_mean_error']:.6f}")
        print(f"  Std error:      {stats['final_std_error']:.6f}")
    
    def save_model(self, model_path: str, threshold_path: str):
        """Save model and threshold state."""
        if self.autoencoder:
            self.autoencoder.save_model(model_path)
        self.threshold.save_state(threshold_path)
        print(f"Model saved to {model_path}")
        print(f"Threshold state saved to {threshold_path}")
    
    def load_model(self, model_path: str, threshold_path: str):
        """Load model and threshold state."""
        self.autoencoder = AutoencoderModel()
        self.autoencoder.load_model(model_path)
        self.threshold.load_state(threshold_path)
        self.is_trained = True
        print(f"Model loaded from {model_path}")
    
    def export_results(self, filepath: str):
        """Export prediction results to JSON."""
        with open(filepath, 'w') as f:
            json.dump(self.prediction_history, f, indent=2)
        print(f"Results exported to {filepath}")


def main():
    """Main demo function."""
    print("\n" + "=" * 60)
    print("  Self-Adaptive Edge-Based Fault Prediction System")
    print("  TinyML and Dynamic Thresholding Demo")
    print("=" * 60)
    
    # Create system
    system = FaultPredictionSystem(
        input_dim=3,
        encoding_dim=2,
        window_size=50,
        sensitivity_k=3.0
    )
    
    # Train
    system.train(n_samples=1000, epochs=50)
    
    # Run simulation
    system.run_realtime_simulation(
        n_samples=50,
        anomaly_ratio=0.1,
        delay=0.05
    )
    
    # Save results
    system.export_results('data/predictions.json')
    
    print("\n" + "=" * 60)
    print("  Demo Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()