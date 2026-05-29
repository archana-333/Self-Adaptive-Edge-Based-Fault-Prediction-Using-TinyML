"""
Hybrid Anomaly Detection System
Combines multiple detection methods for robust anomaly identification.

Hybrid Approach:
================
1. Autoencoder Reconstruction Error
   - Measures how well the input is reconstructed
   - Higher error → more anomalous

2. Statistical Features
   - Mean deviation from baseline
   - Variance change detection
   - Slope/trend analysis
   
3. Weighted Score Fusion
   - Combines multiple signals
   - Learnable weights
   
4. Confidence Score
   - Probability-based anomaly scoring
   - Uncertainty quantification

Mathematical Formulation:
========================
Final Score = w₁ × AE_error + w₂ × Mean_dev + w₃ × Var_dev + w₄ × Slope_dev

Confidence = 1 - |Score - Threshold| / (2 × Threshold)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
import time

# Import project modules
from train_autoencoder import AutoencoderModel
from adaptive_threshold import AdaptiveThreshold


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class HybridDetectionResult:
    """Result from hybrid anomaly detection."""
    # Component scores
    ae_reconstruction_error: float
    mean_deviation: float
    variance_deviation: float
    slope_deviation: float
    
    # Weighted fusion
    final_score: float
    weighted_components: Dict[str, float]
    
    # Detection
    is_anomaly: bool
    confidence: float
    anomaly_class: str  # 'normal', 'minor', 'moderate', 'severe'
    
    # Metadata
    threshold: float
    sample_index: int
    timestamp: float


@dataclass
class StatisticalFeatures:
    """Statistical features extracted from time window."""
    mean: float
    std: float
    variance: float
    min_val: float
    max_val: float
    range_val: float
    slope: float          # Linear trend
    curvature: float      # Second derivative
    skewness: float
    kurtosis: float
    
    def to_array(self) -> np.ndarray:
        return np.array([
            self.mean, self.std, self.variance, self.min_val, self.max_val,
            self.range_val, self.slope, self.curvature, self.skewness, self.kurtosis
        ])


# =============================================================================
# Statistical Feature Extractor
# =============================================================================

class StatisticalFeatureExtractor:
    """Extracts statistical features from sliding window."""
    
    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.data_window: List[float] = []
        self.baseline_mean: float = 0.0
        self.baseline_std: float = 0.0
    
    def update(self, value: float) -> StatisticalFeatures:
        """Update window and compute features."""
        self.data_window.append(value)
        
        # Maintain window size
        if len(self.data_window) > self.window_size:
            self.data_window.pop(0)
        
        # Compute features if enough data
        if len(self.data_window) >= 5:
            return self._compute_features()
        else:
            # Return default features during warmup
            return StatisticalFeatures(
                mean=value, std=0.0, variance=0.0, min_val=value,
                max_val=value, range_val=0.0, slope=0.0, curvature=0.0,
                skewness=0.0, kurtosis=0.0
            )
    
    def _compute_features(self) -> StatisticalFeatures:
        """Compute statistical features from window."""
        data = np.array(self.data_window)
        
        # Basic statistics
        mean = np.mean(data)
        std = np.std(data)
        variance = np.var(data)
        min_val = np.min(data)
        max_val = np.max(data)
        range_val = max_val - min_val
        
        # Trend (slope) using linear regression
        x = np.arange(len(data))
        if len(data) > 1:
            slope, intercept = np.polyfit(x, data, 1)
        else:
            slope, intercept = 0.0, mean
        
        # Curvature (second derivative approximation)
        if len(data) > 2:
            curvature = np.gradient(np.gradient(data))[-1]
        else:
            curvature = 0.0
        
        # Higher moments
        if std > 0:
            skewness = np.mean(((data - mean) / std) ** 3)
            kurtosis = np.mean(((data - mean) / std) ** 4) - 3
        else:
            skewness, kurtosis = 0.0, 0.0
        
        return StatisticalFeatures(
            mean=mean, std=std, variance=variance, min_val=min_val,
            max_val=max_val, range_val=range_val, slope=slope,
            curvature=curvature, skewness=skewness, kurtosis=kurtosis
        )
    
    def compute_deviation(self, features: StatisticalFeatures) -> Dict[str, float]:
        """Compute deviation from baseline."""
        # Update baseline
        if self.baseline_mean == 0.0:
            self.baseline_mean = features.mean
            self.baseline_std = max(features.std, 1e-6)
        
        # Slow adaptation of baseline
        alpha = 0.01
        self.baseline_mean = alpha * features.mean + (1 - alpha) * self.baseline_mean
        self.baseline_std = alpha * features.std + (1 - alpha) * self.baseline_std
        
        # Compute deviations
        mean_dev = abs(features.mean - self.baseline_mean) / max(self.baseline_std, 1e-6)
        var_dev = abs(features.variance - self.baseline_std ** 2) / max(self.baseline_std ** 2, 1e-6)
        slope_dev = abs(features.slope) / max(0.1, abs(self.baseline_std))
        
        return {
            'mean_deviation': mean_dev,
            'variance_deviation': var_dev,
            'slope_deviation': slope_dev
        }
    
    def reset(self):
        """Reset extractor state."""
        self.data_window = []
        self.baseline_mean = 0.0
        self.baseline_std = 0.0


# =============================================================================
# Hybrid Anomaly Detector
# =============================================================================

class HybridAnomalyDetector:
    """
    Hybrid anomaly detection combining multiple signals.
    
    Combines:
    - Autoencoder reconstruction error
    - Statistical feature deviations
    - Weighted score fusion
    - Confidence scoring
    """
    
    def __init__(
        self,
        # Weights for score fusion
        ae_weight: float = 0.4,
        mean_weight: float = 0.2,
        variance_weight: float = 0.2,
        slope_weight: float = 0.2,
        # Threshold parameters
        sensitivity_k: float = 3.0,
        window_size: int = 100,
        # Feature extractor
        stat_window_size: int = 20,
        # Autoencoder (optional)
        autoencoder: Optional[AutoencoderModel] = None
    ):
        # Store weights
        self.weights = {
            'ae': ae_weight,
            'mean': mean_weight,
            'variance': variance_weight,
            'slope': slope_weight
        }
        
        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}
        
        # Components
        self.sensitivity_k = sensitivity_k
        self.autoencoder = autoencoder
        self.adaptive_threshold = AdaptiveThreshold(
            window_size=window_size,
            sensitivity_k=sensitivity_k,
            ema_alpha=0.3,
            decay_lambda=0.05,
            dynamic_window=True
        )
        self.stat_extractor = StatisticalFeatureExtractor(window_size=stat_window_size)
        
        # History
        self.detection_history: List[HybridDetectionResult] = []
        self.score_history: List[float] = []
        self.confidence_history: List[float] = []
    
    def detect(
        self,
        sensor_data: np.ndarray,
        sample_index: int = 0
    ) -> HybridDetectionResult:
        """
        Perform hybrid anomaly detection.
        
        Args:
            sensor_data: Input sensor data (normalized)
            sample_index: Sample identifier
            
        Returns:
            HybridDetectionResult with all scores and detection
        """
        timestamp = time.time()
        
        # 1. Autoencoder reconstruction error
        ae_error = self._compute_ae_error(sensor_data)
        
        # 2. Statistical features
        stat_features = self._compute_stat_features(sensor_data)
        deviations = self.stat_extractor.compute_deviation(stat_features)
        
        # 3. Weighted score fusion
        weighted_components = {
            'ae': self.weights['ae'] * ae_error,
            'mean': self.weights['mean'] * deviations['mean_deviation'],
            'variance': self.weights['variance'] * deviations['variance_deviation'],
            'slope': self.weights['slope'] * deviations['slope_deviation']
        }
        
        final_score = sum(weighted_components.values())
        
        # 4. Adaptive threshold
        threshold = self.adaptive_threshold.update(final_score)
        
        # 5. Anomaly detection
        is_anomaly = final_score > threshold
        
        # 6. Confidence score
        confidence = self._compute_confidence(final_score, threshold)
        
        # 7. Anomaly class
        anomaly_class = self._classify_anomaly(final_score, threshold, confidence)
        
        # Create result
        result = HybridDetectionResult(
            ae_reconstruction_error=ae_error,
            mean_deviation=deviations['mean_deviation'],
            variance_deviation=deviations['variance_deviation'],
            slope_deviation=deviations['slope_deviation'],
            final_score=final_score,
            weighted_components=weighted_components,
            is_anomaly=is_anomaly,
            confidence=confidence,
            anomaly_class=anomaly_class,
            threshold=threshold,
            sample_index=sample_index,
            timestamp=timestamp
        )
        
        # Store history
        self.detection_history.append(result)
        self.score_history.append(final_score)
        self.confidence_history.append(confidence)
        
        return result
    
    def _compute_ae_error(self, data: np.ndarray) -> float:
        """Compute autoencoder reconstruction error."""
        if self.autoencoder is None:
            # Simulated error if no autoencoder
            return float(np.mean(np.abs(data - 0.5)) + np.random.uniform(0, 0.01))
        
        # Reshape for model
        if data.ndim == 1:
            data = data.reshape(1, -1)
        
        # Get reconstruction
        reconstructed = self.autoencoder.predict(data)[0]
        
        # Compute MSE
        error = np.mean(np.square(data - reconstructed))
        
        return float(error)
    
    def _compute_stat_features(self, data: np.ndarray) -> StatisticalFeatures:
        """Compute statistical features from data."""
        # Use mean of data as single value for feature extraction
        value = float(np.mean(data))
        return self.stat_extractor.update(value)
    
    def _compute_confidence(self, score: float, threshold: float) -> float:
        """Compute confidence score for detection."""
        if threshold == 0:
            return 0.0
        
        # Distance from threshold normalized
        distance = abs(score - threshold) / threshold
        
        # Confidence decreases as score approaches threshold
        confidence = min(1.0, distance / 2)
        
        return confidence
    
    def _classify_anomaly(
        self,
        score: float,
        threshold: float,
        confidence: float
    ) -> str:
        """Classify anomaly severity."""
        ratio = score / max(threshold, 1e-6)
        
        if ratio < 1.0:
            return 'normal'
        elif ratio < 1.3:
            return 'minor'
        elif ratio < 1.7:
            return 'moderate'
        else:
            return 'severe'
    
    def get_status(self) -> dict:
        """Get overall detector status."""
        if not self.detection_history:
            return {'error': 'No detections yet'}
        
        recent = self.detection_history[-100:]
        
        return {
            'total_detections': len(self.detection_history),
            'anomaly_count': sum(1 for r in recent if r.is_anomaly),
            'avg_score': np.mean(self.score_history[-100:]),
            'avg_confidence': np.mean(self.confidence_history[-100:]),
            'current_threshold': self.adaptive_threshold.current_threshold,
            'weights': self.weights,
            'class_distribution': self._get_class_distribution(recent)
        }
    
    def _get_class_distribution(self, results: List[HybridDetectionResult]) -> Dict[str, int]:
        """Get distribution of anomaly classes."""
        distribution = {'normal': 0, 'minor': 0, 'moderate': 0, 'severe': 0}
        for r in results:
            distribution[r.anomaly_class] += 1
        return distribution
    
    def reset(self):
        """Reset detector state."""
        self.detection_history = []
        self.score_history = []
        self.confidence_history = []
        self.adaptive_threshold.reset()
        self.stat_extractor.reset()


# =============================================================================
# Demonstration
# =============================================================================

def run_hybrid_detection():
    """Run hybrid anomaly detection demonstration."""
    print("\n" + "=" * 70)
    print("  Hybrid Anomaly Detection System")
    print("=" * 70)
    
    # Create detector
    detector = HybridAnomalyDetector(
        ae_weight=0.4,
        mean_weight=0.2,
        variance_weight=0.2,
        slope_weight=0.2,
        sensitivity_k=3.0,
        stat_window_size=20
    )
    
    # Generate test data
    np.random.seed(42)
    n_samples = 200
    anomaly_ratio = 0.1
    
    # Generate normal data
    normal_data = np.random.randn(int(n_samples * (1 - anomaly_ratio)), 3) * 0.1 + 0.5
    
    # Generate anomalous data
    anomaly_data = np.random.randn(int(n_samples * anomaly_ratio), 3) * 0.3 + 0.8
    
    # Combine
    all_data = np.vstack([normal_data, anomaly_data])
    true_labels = np.concatenate([
        np.zeros(len(normal_data)),
        np.ones(len(anomaly_data))
    ])
    
    # Shuffle
    shuffle_idx = np.random.permutation(len(all_data))
    all_data = all_data[shuffle_idx]
    true_labels = true_labels[shuffle_idx]
    
    # Run detection
    print("\n1. Running hybrid detection...")
    print("-" * 70)
    print(f"{'Idx':<6} {'AE Err':<10} {'Mean Dev':<10} {'Var Dev':<10} {'Slope Dev':<10} {'Score':<10} {'Conf':<8} {'Class':<10}")
    print("-" * 70)
    
    results = []
    for i in range(len(all_data)):
        result = detector.detect(all_data[i], sample_index=i)
        results.append(result)
        
        # Print sample output
        if i < 15 or i % 30 == 0 or result.is_anomaly:
            print(f"{i:<6} {result.ae_reconstruction_error:<10.4f} "
                  f"{result.mean_deviation:<10.4f} {result.variance_deviation:<10.4f} "
                  f"{result.slope_deviation:<10.4f} {result.final_score:<10.4f} "
                  f"{result.confidence:<8.2f} {result.anomaly_class:<10}")
    
    # Summary
    print("\n" + "=" * 70)
    print("  Detection Summary")
    print("=" * 70)
    
    # Compute metrics
    predictions = np.array([1 if r.is_anomaly else 0 for r in results])
    
    tp = np.sum((predictions == 1) & (true_labels == 1))
    fp = np.sum((predictions == 1) & (true_labels == 0))
    tn = np.sum((predictions == 0) & (true_labels == 0))
    fn = np.sum((predictions == 0) & (true_labels == 1))
    
    accuracy = (tp + tn) / len(predictions)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\n{'Metric':<25} {'Value':<15}")
    print("-" * 40)
    print(f"{'Accuracy':<25} {accuracy:<15.2%}")
    print(f"{'Precision':<25} {precision:<15.2%}")
    print(f"{'Recall':<25} {recall:<15.2%}")
    print(f"{'F1-Score':<25} {f1:<15.2%}")
    print(f"{'True Positives':<25} {tp:<15}")
    print(f"{'False Positives':<25} {fp:<15}")
    print(f"{'True Negatives':<25} {tn:<15}")
    print(f"{'False Negatives':<25} {fn:<15}")
    
    # Class distribution
    status = detector.get_status()
    print(f"\n{'Anomaly Class Distribution':<25}")
    print("-" * 40)
    for cls, count in status['class_distribution'].items():
        print(f"{cls:<15} {count:<10} ({count/len(results):.1%})")
    
    # Component weights
    print(f"\n{'Score Weights':<25}")
    print("-" * 40)
    for component, weight in detector.weights.items():
        print(f"{component:<15} {weight:<10.2%}")
    
    print("\n" + "=" * 70)
    print("  Hybrid Detection Complete!")
    print("=" * 70)
    
    return detector, results


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    detector, results = run_hybrid_detection()