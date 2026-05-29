"""
Preprocessing Utilities
Data preprocessing functions for noise filtering and normalization.
"""

import numpy as np
from typing import Tuple, Optional


def moving_average_filter(
    data: np.ndarray, 
    window_size: int = 5
) -> np.ndarray:
    """
    Apply moving average filter to smooth data.
    
    Args:
        data: Input data array
        window_size: Size of moving average window
        
    Returns:
        Filtered data
    """
    if window_size < 2:
        return data
    
    # Create moving average kernel
    kernel = np.ones(window_size) / window_size
    
    # Apply along first axis
    if data.ndim == 1:
        if data.shape[0] < window_size:
            return data.copy()
        return np.convolve(data, kernel, mode='same')
    else:
        if data.shape[0] < window_size:
            return data.copy()
        filtered = np.zeros_like(data)
        for i in range(data.shape[1]):
            conv = np.convolve(data[:, i], kernel, mode='same')
            filtered[:, i] = conv[:data.shape[0]]
        return filtered


def min_max_normalize(
    data: np.ndarray,
    feature_range: Tuple[float, float] = (0, 1)
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Normalize data to specified range using Min-Max scaling.
    
    Formula: X_norm = (X - X_min) / (X_max - X_min) * (max - min) + min
    
    Args:
        data: Input data
        feature_range: Target (min, max) range
        
    Returns:
        Tuple of (normalized data, (data_min, data_max))
    """
    data_min = np.min(data, axis=0)
    data_max = np.max(data, axis=0)
    
    # Avoid division by zero
    data_range = data_max - data_min
    data_range[data_range == 0] = 1
    
    min_val, max_val = feature_range
    normalized = (data - data_min) / data_range * (max_val - min_val) + min_val
    
    return normalized, (data_min, data_max)


def min_max_denormalize(
    normalized_data: np.ndarray,
    data_range: Tuple[np.ndarray, np.ndarray],
    feature_range: Tuple[float, float] = (0, 1)
) -> np.ndarray:
    """
    Reverse Min-Max normalization.
    
    Args:
        normalized_data: Normalized data
        data_range: Original (data_min, data_max)
        feature_range: Original (min, max) used for normalization
        
    Returns:
        Original scale data
    """
    data_min, data_max = data_range
    min_val, max_val = feature_range
    
    data_range = data_max - data_min
    data_range[data_range == 0] = 1
    
    original = (
        (normalized_data - min_val) / (max_val - min_val) * data_range + data_min
    )
    
    return original


def z_score_normalize(
    data: np.ndarray
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Normalize data using Z-score standardization.
    
    Formula: X_norm = (X - mean) / std
    
    Args:
        data: Input data
        
    Returns:
        Tuple of (normalized data, (mean, std))
    """
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    
    # Avoid division by zero
    std[std == 0] = 1
    
    normalized = (data - mean) / std
    
    return normalized, (mean, std)


def z_score_denormalize(
    normalized_data: np.ndarray,
    stats: Tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """
    Reverse Z-score normalization.
    
    Args:
        normalized_data: Normalized data
        stats: Original (mean, std)
        
    Returns:
        Original scale data
    """
    mean, std = stats
    return normalized_data * std + mean


def exponential_moving_average(
    data: np.ndarray, 
    alpha: float = 0.3
) -> np.ndarray:
    """
    Apply exponential moving average filter.
    
    Args:
        data: Input data
        alpha: Smoothing factor (0-1), higher = more smoothing
        
    Returns:
        Smoothed data
    """
    if data.ndim == 1:
        result = np.zeros_like(data)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i-1]
        return result
    else:
        result = np.zeros_like(data)
        result[0] = data[0]
        for i in range(1, data.shape[0]):
            result[i] = alpha * data[i] + (1 - alpha) * result[i-1]
        return result


def remove_outliers(
    data: np.ndarray, 
    threshold: float = 3.0
) -> np.ndarray:
    """
    Remove outliers using z-score method.
    
    Args:
        data: Input data
        threshold: Z-score threshold for outlier detection
        
    Returns:
        Data with outliers clipped
    """
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    std[std == 0] = 1
    
    z_scores = np.abs((data - mean) / std)
    clipped = np.clip(data, mean - threshold * std, mean + threshold * std)
    
    return clipped


def create_sequences(
    data: np.ndarray, 
    sequence_length: int = 10,
    step: int = 1
) -> np.ndarray:
    """
    Create sequences from time-series data.
    
    Args:
        data: Input time-series data
        sequence_length: Length of each sequence
        step: Step size between sequences
        
    Returns:
        Array of sequences of shape (n_sequences, sequence_length, n_features)
    """
    sequences = []
    for i in range(0, len(data) - sequence_length + 1, step):
        seq = data[i:i + sequence_length]
        sequences.append(seq)
    
    return np.array(sequences)


class DataPreprocessor:
    """Class-based preprocessor for consistent transformations."""
    
    def __init__(self, method: str = 'minmax'):
        """
        Initialize preprocessor.
        
        Args:
            method: Normalization method ('minmax' or 'zscore')
        """
        self.method = method
        self.data_min = None
        self.data_max = None
        self.mean = None
        self.std = None
        self.is_fitted = False
    
    def fit(self, data: np.ndarray):
        """Fit preprocessor to training data."""
        if self.method == 'minmax':
            self.data_min = np.min(data, axis=0)
            self.data_max = np.max(data, axis=0)
        elif self.method == 'zscore':
            self.mean = np.mean(data, axis=0)
            self.std = np.std(data, axis=0)
            self.std[self.std == 0] = 1
        
        self.is_fitted = True
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data using fitted parameters."""
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted. Call fit() first.")
        
        if self.method == 'minmax':
            data_range = self.data_max - self.data_min
            data_range[data_range == 0] = 1
            return (data - self.data_min) / data_range
        
        elif self.method == 'zscore':
            return (data - self.mean) / self.std
    
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(data)
        return self.transform(data)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Reverse transformation."""
        if self.method == 'minmax':
            data_range = self.data_max - self.data_min
            data_range[data_range == 0] = 1
            return data * data_range + self.data_min
        
        elif self.method == 'zscore':
            return data * self.std + self.mean


if __name__ == "__main__":
    # Demo preprocessing
    print("Preprocessing Utilities Demo")
    print("=" * 40)
    
    # Generate sample data
    np.random.seed(42)
    data = np.random.randn(100, 3) * 0.5 + np.array([0.5, 50, 2])
    
    print(f"Original data shape: {data.shape}")
    print(f"Original stats:")
    print(f"  Mean: {np.mean(data, axis=0)}")
    print(f"  Std: {np.std(data, axis=0)}")
    
    # Test minmax normalization
    normalized, (d_min, d_max) = min_max_normalize(data)
    print(f"\nMin-Max normalized:")
    print(f"  Range: [{normalized.min():.2f}, {normalized.max():.2f}]")
    
    # Test moving average
    filtered = moving_average_filter(data, window_size=5)
    print(f"\nAfter moving average filter:")
    print(f"  Shape: {filtered.shape}")
    
    # Test preprocessor class
    preprocessor = DataPreprocessor(method='minmax')
    transformed = preprocessor.fit_transform(data)
    print(f"\nDataPreprocessor class:")
    print(f"  Fitted: {preprocessor.is_fitted}")
    print(f"  Transformed range: [{transformed.min():.2f}, {transformed.max():.2f}]")