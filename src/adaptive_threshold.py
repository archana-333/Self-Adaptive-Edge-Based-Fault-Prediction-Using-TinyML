"""
Adaptive Threshold Module (UPGRADED)
Implements advanced time-decay weighted adaptive thresholding for anomaly detection.

Key Improvements over v1:
- Exponential Moving Average (EMA) for mean and variance
- Time-decay weighted threshold (recent errors weighted higher)
- Dynamic window size adjustment based on variance stability
- Adaptive learning rate (faster during anomalies, slower during stable periods)

Mathematical Formulation:
=========================
1. EMA for Mean:
   μ_t = α × e_t + (1-α) × μ_{t-1}
   
2. EMA for Variance:
   σ²_t = α × (e_t - μ_t)² + (1-α) × σ²_{t-1}
   
3. Time-Decay Weighted Threshold:
   threshold(t) = μ_weighted + k × σ_weighted
   
   Where:
   - μ_weighted = Σ(w_i × e_i) / Σ(w_i)
   - σ_weighted = √(Σ(w_i × (e_i - μ)²) / Σ(w_i))
   - w_i = exp(-λ × (t - i))  (exponential decay weights)
   
4. Dynamic Window Adjustment:
   window_size = base_window × (1 + β × CV)
   Where CV = std/mean (coefficient of variation)
   
5. Adaptive Learning Rate:
   α_fast = α × (1 + γ)  during anomaly
   α_slow = α × (1 - γ)  during stable period
"""

import numpy as np
from typing import List, Optional, Deque, Tuple
from collections import deque
import json
import time


class AdaptiveThreshold:
    """
    Advanced Self-adaptive threshold mechanism with time-decay weighting.
    
    Upgraded from v1: Now uses EMA and dynamic adaptation.
    """
    
    def __init__(
        self,
        window_size: int = 100,
        sensitivity_k: float = 3.0,
        initial_threshold: Optional[float] = None,
        min_threshold: float = 1e-6,
        max_threshold: float = 1.0,
        # New parameters for upgraded version
        ema_alpha: float = 0.3,           # EMA smoothing factor
        decay_lambda: float = 0.05,        # Time-decay rate
        dynamic_window: bool = True,      # Enable dynamic window
        base_learning_rate: float = 0.3,  # Base learning rate
        anomaly_learning_boost: float = 0.2  # Learning rate boost during anomaly
    ):
        """
        Initialize advanced adaptive threshold.
        
        Args:
            window_size: Base number of recent errors to consider
            sensitivity_k: Sensitivity constant (higher = more sensitive)
            initial_threshold: Starting threshold value
            min_threshold: Minimum allowed threshold
            max_threshold: Maximum allowed threshold
            ema_alpha: EMA smoothing factor (0-1, higher = more responsive)
            decay_lambda: Time-decay rate for weighted threshold
            dynamic_window: Enable dynamic window size adjustment
            base_learning_rate: Base learning rate for EMA
            anomaly_learning_boost: Boost factor during anomaly detection
        """
        # Core parameters
        self.window_size = window_size
        self.base_window_size = window_size
        self.sensitivity_k = sensitivity_k
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        
        # EMA parameters
        self.ema_alpha = ema_alpha
        self.current_alpha = ema_alpha
        
        # Time-decay parameters
        self.decay_lambda = decay_lambda
        
        # Dynamic window parameters
        self.dynamic_window = dynamic_window
        self.cv_threshold = 0.3  # CV threshold for window adjustment
        
        # Adaptive learning rate
        self.base_learning_rate = base_learning_rate
        self.anomaly_learning_boost = anomaly_learning_boost
        
        # Error history buffer
        self.error_window: Deque[float] = deque(maxlen=window_size * 2)
        
        # EMA state
        self.ema_mean = 0.0
        self.ema_variance = 0.0
        self.ema_std = 0.0
        
        # Weighted statistics
        self.weighted_mean = 0.0
        self.weighted_variance = 0.0
        self.weighted_std = 0.0
        
        # Current threshold
        self.current_threshold = initial_threshold if initial_threshold else 0.0
        
        # Coefficient of variation
        self.coefficient_of_variation = 0.0
        
        # Stability tracking
        self.stable_count = 0
        self.anomaly_count = 0
        self.is_stable = True
        
        # Logging
        self.threshold_history: List[float] = []
        self.error_history: List[float] = []
        self.alpha_history: List[float] = []
        self.window_size_history: List[int] = []
        
        # Timing
        self.start_time = time.time()
    
    def _compute_time_decay_weights(self, n: int) -> np.ndarray:
        """
        Compute exponential time-decay weights.
        
        w_i = exp(-λ × (n - i)) for i = 0, 1, ..., n-1
        
        Args:
            n: Number of samples
            
        Returns:
            Array of decay weights
        """
        indices = np.arange(n)
        weights = np.exp(-self.decay_lambda * (n - 1 - indices))
        return weights / weights.sum()  # Normalize
    
    def _compute_weighted_statistics(self, errors: np.ndarray) -> Tuple[float, float]:
        """
        Compute time-decay weighted mean and variance.
        
        Args:
            errors: Array of error values
            
        Returns:
            Tuple of (weighted_mean, weighted_std)
        """
        n = len(errors)
        if n < 2:
            return errors[-1] if n > 0 else 0.0, 0.0
        
        weights = self._compute_time_decay_weights(n)
        
        # Weighted mean
        weighted_mean = np.sum(weights * errors)
        
        # Weighted variance
        weighted_var = np.sum(weights * (errors - weighted_mean) ** 2)
        weighted_std = np.sqrt(weighted_var)
        
        return weighted_mean, weighted_std
    
    def _update_ema(self, error: float) -> Tuple[float, float, float]:
        """
        Update EMA for mean and variance.
        
        μ_t = α × e_t + (1-α) × μ_{t-1}
        σ²_t = α × (e_t - μ_t)² + (1-α) × σ²_{t-1}
        
        Args:
            error: New error value
            
        Returns:
            Tuple of (ema_mean, ema_variance, ema_std)
        """
        # Update EMA mean
        self.ema_mean = self.current_alpha * error + (1 - self.current_alpha) * self.ema_mean
        
        # Update EMA variance
        squared_diff = (error - self.ema_mean) ** 2
        self.ema_variance = self.current_alpha * squared_diff + (1 - self.current_alpha) * self.ema_variance
        self.ema_std = np.sqrt(self.ema_variance)
        
        # Clamp to prevent numerical issues
        self.ema_variance = max(self.ema_variance, 1e-10)
        self.ema_std = max(self.ema_std, 1e-10)
        
        return self.ema_mean, self.ema_variance, self.ema_std
    
    def _adjust_window_size(self):
        """
        Dynamically adjust window size based on coefficient of variation.
        
        window_size = base_window × (1 + β × CV)
        
        Where CV = std/mean (coefficient of variation)
        """
        if not self.dynamic_window or len(self.error_window) < 10:
            return
        
        # Compute CV
        if self.ema_mean > 0:
            self.coefficient_of_variation = self.ema_std / self.ema_mean
        else:
            self.coefficient_of_variation = 0.0
        
        # Adjust window size
        beta = 0.5  # Scaling factor
        new_window = int(self.base_window_size * (1 + beta * self.coefficient_of_variation))
        new_window = int(np.clip(new_window, 50, 500))  # Clamp and cast to Python int
        
        # Update window size
        self.window_size = new_window
        self.error_window = deque(self.error_window, maxlen=new_window)
    
    def _adapt_learning_rate(self, is_anomaly: bool):
        """
        Adapt learning rate based on current state.
        
        - Faster adaptation during anomalies
        - Slower adaptation during stable periods
        
        Args:
            is_anomaly: Whether anomaly was detected
        """
        if is_anomaly:
            self.anomaly_count += 1
            self.stable_count = 0
            self.is_stable = False
            
            # Boost learning rate during anomaly
            self.current_alpha = min(
                self.base_learning_rate * (1 + self.anomaly_learning_boost),
                0.95
            )
        else:
            self.stable_count += 1
            self.anomaly_count = 0
            
            # Gradually stabilize
            if self.stable_count > 20:
                self.is_stable = True
            
            # Reduce learning rate during stable period
            self.current_alpha = max(
                self.base_learning_rate * (1 - 0.1 * min(self.stable_count / 100, 0.5)),
                0.05
            )
    
    def update(self, error: float) -> float:
        """
        Update threshold with new error value using advanced algorithm.
        
        Args:
            error: New reconstruction error
            
        Returns:
            Updated threshold value
        """
        # Add error to window
        self.error_window.append(error)
        self.error_history.append(error)
        
        # Update EMA statistics
        self._update_ema(error)
        
        # Compute weighted statistics if enough data
        if len(self.error_window) >= 10:
            errors = np.array(self.error_window)
            
            # Time-decay weighted statistics
            self.weighted_mean, self.weighted_std = self._compute_weighted_statistics(errors)
            
            # Dynamic window adjustment
            self._adjust_window_size()
            
            # Compute threshold using weighted statistics
            # Combined: EMA + Weighted + Base
            ema_threshold = self.ema_mean + self.sensitivity_k * self.ema_std
            weighted_threshold = self.weighted_mean + self.sensitivity_k * self.weighted_std
            
            # Blend thresholds (favor weighted for stability)
            self.current_threshold = 0.3 * ema_threshold + 0.7 * weighted_threshold
        else:
            # Initial threshold during warmup
            self.current_threshold = max(error * 1.5, self.min_threshold)
        
        # Clamp threshold
        self.current_threshold = np.clip(
            self.current_threshold,
            self.min_threshold,
            self.max_threshold
        )
        
        # Log history
        self.threshold_history.append(self.current_threshold)
        self.alpha_history.append(self.current_alpha)
        self.window_size_history.append(self.window_size)
        
        return self.current_threshold
    
    def detect(self, error: float) -> bool:
        """
        Detect if error indicates anomaly using upgraded algorithm.
        
        Args:
            error: Current reconstruction error
            
        Returns:
            True if anomaly detected, False otherwise
        """
        # Update threshold first
        self.update(error)
        
        # Compare with threshold
        is_anomaly = error > self.current_threshold
        
        # Adapt learning rate based on detection
        self._adapt_learning_rate(is_anomaly)
        
        return is_anomaly
    
    def get_status(self, error: float) -> dict:
        """
        Get detailed status information.
        
        Args:
            error: Current reconstruction error
            
        Returns:
            Dictionary with status information
        """
        is_anomaly = self.detect(error)
        
        return {
            'error': float(error),
            'threshold': float(self.current_threshold),
            'mean_error': float(self.ema_mean),
            'std_error': float(self.ema_std),
            'ema_mean': float(self.ema_mean),
            'ema_std': float(self.ema_std),
            'weighted_mean': float(self.weighted_mean),
            'weighted_std': float(self.weighted_std),
            'coefficient_of_variation': float(self.coefficient_of_variation),
            'current_alpha': float(self.current_alpha),
            'window_size': self.window_size,
            'is_anomaly': is_anomaly,
            'is_stable': self.is_stable,
            'sensitivity_k': self.sensitivity_k
        }
    
    def reset(self):
        """Reset threshold state."""
        self.error_window.clear()
        self.error_history.clear()
        self.threshold_history.clear()
        self.alpha_history.clear()
        self.window_size_history.clear()
        
        self.ema_mean = 0.0
        self.ema_variance = 0.0
        self.ema_std = 0.0
        self.weighted_mean = 0.0
        self.weighted_variance = 0.0
        self.weighted_std = 0.0
        
        self.current_threshold = 0.0
        self.coefficient_of_variation = 0.0
        self.stable_count = 0
        self.anomaly_count = 0
        self.is_stable = True
        self.current_alpha = self.ema_alpha
    
    def set_sensitivity(self, k: float):
        """Adjust sensitivity."""
        self.sensitivity_k = np.clip(k, 1.0, 5.0)
    
    def get_statistics(self) -> dict:
        """Get overall statistics."""
        if len(self.error_history) == 0:
            return {}
        
        return {
            'total_errors': len(self.error_history),
            'final_threshold': float(self.current_threshold),
            'final_mean_error': float(self.ema_mean),
            'final_std_error': float(self.ema_std),
            'final_ema_mean': float(self.ema_mean),
            'final_ema_std': float(self.ema_std),
            'final_weighted_mean': float(self.weighted_mean),
            'final_weighted_std': float(self.weighted_std),
            'final_cv': float(self.coefficient_of_variation),
            'avg_window_size': np.mean(self.window_size_history) if self.window_size_history else self.window_size,
            'avg_alpha': np.mean(self.alpha_history) if self.alpha_history else self.ema_alpha,
            'anomaly_count': self.anomaly_count,
            'stable_count': self.stable_count
        }
    
    def save_state(self, filepath: str):
        """Save threshold state to file."""
        state = {
            'window_size': self.window_size,
            'base_window_size': self.base_window_size,
            'sensitivity_k': self.sensitivity_k,
            'ema_alpha': self.ema_alpha,
            'decay_lambda': self.decay_lambda,
            'current_threshold': float(self.current_threshold),
            'ema_mean': float(self.ema_mean),
            'ema_std': float(self.ema_std),
            'weighted_mean': float(self.weighted_mean),
            'weighted_std': float(self.weighted_std),
            'error_history': self.error_history[-1000:],
            'threshold_history': self.threshold_history[-1000:],
            'alpha_history': self.alpha_history[-1000:],
            'window_size_history': self.window_size_history[-1000:]
        }
        
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2)
        
        print(f"State saved to {filepath}")
    
    def load_state(self, filepath: str):
        """Load threshold state from file."""
        with open(filepath, 'r') as f:
            state = json.load(f)
        
        self.window_size = state['window_size']
        self.base_window_size = state['base_window_size']
        self.sensitivity_k = state['sensitivity_k']
        self.ema_alpha = state['ema_alpha']
        self.decay_lambda = state['decay_lambda']
        self.current_threshold = state['current_threshold']
        self.ema_mean = state['ema_mean']
        self.ema_std = state['ema_std']
        self.weighted_mean = state['weighted_mean']
        self.weighted_std = state['weighted_std']
        self.error_history = state['error_history']
        self.threshold_history = state['threshold_history']
        self.alpha_history = state['alpha_history']
        self.window_size_history = state['window_size_history']
        
        self.error_window = deque(self.error_history[-self.window_size:], maxlen=self.window_size)
        
        print(f"State loaded from {filepath}")

    def set_sensitivity(self, k: float):
        """
        Adjust sensitivity.
        
        Args:
            k: New sensitivity constant (2-5 typical)
        """
        self.sensitivity_k = np.clip(k, 1.0, 5.0)


class MultiSensorThreshold(AdaptiveThreshold):
    """Extended threshold for multi-sensor with weighted detection."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sensor_weights = None
    
    def set_sensor_weights(self, weights: List[float]):
        """Set weights for each sensor."""
        self.sensor_weights = weights
    
    def detect_multi(self, errors: List[float]) -> bool:
        """
        Detect anomaly using multiple sensor errors.
        
        Args:
            errors: List of errors for each sensor
            
        Returns:
            True if weighted anomaly detected
        """
        if self.sensor_weights is None:
            # Equal weights
            weights = [1.0 / len(errors)] * len(errors)
        else:
            weights = self.sensor_weights
        
        # Weighted error
        weighted_error = sum(e * w for e, w in zip(errors, weights))
        
        return self.detect(weighted_error)


def demo_adaptive_threshold():
    """Demo the adaptive threshold mechanism."""
    from simulate_data import SensorDataSimulator
    from train_autoencoder import AutoencoderModel
    
    print("=" * 60)
    print("Adaptive Threshold Demo")
    print("=" * 60)
    
    # Generate data
    simulator = SensorDataSimulator(seed=42)
    X, y = simulator.generate_dataset(n_samples=500, anomaly_ratio=0.1)
    
    # Train autoencoder on normal data only
    print("\n1. Training autoencoder on normal data...")
    normal_mask = y == 0
    X_normal = X[normal_mask]
    
    autoencoder = AutoencoderModel(input_dim=3, encoding_dim=2, hidden_dims=[32, 16])
    autoencoder.build_model()
    autoencoder.train(X_normal, epochs=30, batch_size=32, verbose=0)
    
    # Compute errors for all data
    print("2. Computing reconstruction errors...")
    errors = autoencoder.compute_reconstruction_error(X)
    
    # Initialize adaptive threshold
    print("3. Running adaptive threshold detection...")
    threshold = AdaptiveThreshold(window_size=50, sensitivity_k=3.0)
    
    # Process each sample
    results = []
    for i, (error, label) in enumerate(zip(errors, y)):
        status = threshold.get_status(error)
        results.append(status)
        
        if i < 10 or i % 50 == 0:
            print(f"  Sample {i:4d}: Error={status['error']:.6f}, "
                  f"Threshold={status['threshold']:.6f}, "
                  f"Anomaly={status['is_anomaly']} (actual={int(label)})")
    
    # Summary
    stats = threshold.get_statistics()
    print(f"\n4. Summary:")
    print(f"   Total samples: {len(errors)}")
    print(f"   Final threshold: {stats['final_threshold']:.6f}")
    print(f"   Mean error: {stats['final_mean_error']:.6f}")
    print(f"   Std error: {stats['final_std_error']:.6f}")
    
    # Count detections
    detected = sum(1 for r in results if r['is_anomaly'])
    actual = int(np.sum(y))
    print(f"\n   Detected anomalies: {detected}")
    print(f"   Actual anomalies: {actual}")
    print(f"   Detection rate: {detected/actual:.2%}")


if __name__ == "__main__":
    demo_adaptive_threshold()