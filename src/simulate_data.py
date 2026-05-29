"""
Data Simulation Module
Generates synthetic sensor data for training and testing the fault prediction system.
Supports: vibration, temperature, current sensors with normal and anomaly patterns.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional


class SensorDataSimulator:
    """Simulates time-series sensor data with normal and anomaly patterns."""
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)
    
    def generate_normal_data(
        self, 
        n_samples: int = 1000, 
        n_features: int = 3,
        noise_level: float = 0.05
    ) -> np.ndarray:
        """
        Generate normal operating condition sensor data.
        
        Args:
            n_samples: Number of time steps to generate
            n_features: Number of sensor types (vibration, temperature, current)
            noise_level: Standard deviation of Gaussian noise
            
        Returns:
            Normalized sensor data array of shape (n_samples, n_features)
        """
        t = np.linspace(0, 10 * np.pi, n_samples)
        
        # Base patterns for each sensor type
        data = np.zeros((n_samples, n_features))
        
        # Vibration: sinusoidal with harmonics
        data[:, 0] = (
            0.5 * np.sin(t) + 
            0.2 * np.sin(2 * t + 0.5) + 
            0.1 * np.sin(3 * t + 1.0) +
            np.random.normal(0, noise_level, n_samples)
        )
        
        # Temperature: slow varying with daily pattern
        data[:, 1] = (
            50 + 
            10 * np.sin(t / 10) + 
            np.random.normal(0, noise_level * 2, n_samples)
        )
        
        # Current: periodic with load variations
        data[:, 2] = (
            2.0 + 
            0.5 * np.sin(t / 2) + 
            0.3 * np.sin(t / 0.5) +
            np.random.normal(0, noise_level, n_samples)
        )
        
        return data
    
    def inject_anomalies(
        self, 
        data: np.ndarray, 
        anomaly_ratio: float = 0.05,
        anomaly_magnitude: float = 3.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inject anomalies into normal data.
        
        Args:
            data: Normal sensor data
            anomaly_ratio: Fraction of data points to make anomalous
            anomaly_magnitude: Multiplier for anomaly severity
            
        Returns:
            Tuple of (data with anomalies, anomaly labels)
        """
        anomalous_data = data.copy()
        labels = np.zeros(len(data))
        
        n_anomalies = int(len(data) * anomaly_ratio)
        anomaly_indices = np.random.choice(len(data), n_anomalies, replace=False)
        
        for idx in anomaly_indices:
            # Randomly choose sensor and anomaly type
            sensor_idx = np.random.randint(0, data.shape[1])
            anomaly_type = np.random.randint(0, 3)
            
            if anomaly_type == 0:
                # Spike anomaly
                anomalous_data[idx, sensor_idx] += anomaly_magnitude * np.std(data[:, sensor_idx])
            elif anomaly_type == 1:
                # Drift anomaly
                anomalous_data[idx, sensor_idx] += anomaly_magnitude * 0.5 * np.std(data[:, sensor_idx])
                if idx > 0:
                    anomalous_data[idx, sensor_idx] = anomalous_data[idx-1, sensor_idx]
            else:
                # Sudden shift anomaly
                anomalous_data[idx, sensor_idx] -= anomaly_magnitude * np.std(data[:, sensor_idx])
            
            labels[idx] = 1
        
        return anomalous_data, labels
    
    def generate_dataset(
        self, 
        n_samples: int = 1000,
        n_features: int = 3,
        anomaly_ratio: float = 0.05,
        noise_level: float = 0.05
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate complete dataset with normal and anomaly samples.
        
        Args:
            n_samples: Total number of samples
            n_features: Number of sensor features
            anomaly_ratio: Ratio of anomalies in dataset
            noise_level: Noise level for normal data
            
        Returns:
            Tuple of (sensor data, anomaly labels)
        """
        normal_data = self.generate_normal_data(n_samples, n_features, noise_level)
        data, labels = self.inject_anomalies(normal_data, anomaly_ratio)
        return data, labels
    
    def generate_batch(
        self, 
        batch_size: int = 32,
        n_features: int = 3
    ) -> np.ndarray:
        """
        Generate a single batch of normal data for real-time simulation.
        
        Args:
            batch_size: Number of samples in batch
            n_features: Number of sensor features
            
        Returns:
            Batch of sensor data
        """
        return self.generate_normal_data(batch_size, n_features, noise_level=0.05)


def save_dataset(data: np.ndarray, labels: np.ndarray, filepath: str):
    """Save dataset to CSV file."""
    df = pd.DataFrame(data, columns=['vibration', 'temperature', 'current'])
    df['label'] = labels
    df.to_csv(filepath, index=False)
    print(f"Dataset saved to {filepath}")


if __name__ == "__main__":
    # Demo: Generate and visualize sample data
    simulator = SensorDataSimulator()
    
    # Generate training data
    X_train, y_train = simulator.generate_dataset(
        n_samples=2000, 
        anomaly_ratio=0.05
    )
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Anomaly ratio: {np.sum(y_train) / len(y_train):.2%}")
    print(f"Data statistics:")
    print(f"  Vibration - Mean: {X_train[:, 0].mean():.3f}, Std: {X_train[:, 0].std():.3f}")
    print(f"  Temperature - Mean: {X_train[:, 1].mean():.3f}, Std: {X_train[:, 1].std():.3f}")
    print(f"  Current - Mean: {X_train[:, 2].mean():.3f}, Std: {X_train[:, 2].std():.3f}")