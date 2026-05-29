"""
Multi-Device Fault Prediction System
Extends the adaptive threshold to support device-specific learning.

Each device maintains its own:
- Statistical profile (EMA mean, variance)
- Adaptive threshold
- Baseline behavior
- Learning history

This enables:
- Device-specific anomaly detection
- Personalized thresholds per device
- Baseline drift tracking
- Cross-device comparison
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque
import json
import time
import copy

# Import the base adaptive threshold
from adaptive_threshold import AdaptiveThreshold


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class DeviceProfile:
    """
    Statistical profile for a single device.
    
    Stores device-specific baseline behavior and learning state.
    """
    device_id: str
    device_name: str
    device_type: str = "generic"
    
    # Statistical baseline
    baseline_mean: float = 0.0
    baseline_std: float = 0.0
    baseline_min: float = 0.0
    baseline_max: float = 0.0
    
    # EMA state
    ema_mean: float = 0.0
    ema_variance: float = 0.0
    ema_std: float = 0.0
    
    # Threshold
    current_threshold: float = 0.0
    sensitivity_k: float = 3.0
    
    # Learning state
    sample_count: int = 0
    anomaly_count: int = 0
    last_update_time: float = 0.0
    
    # Drift tracking
    drift_score: float = 0.0
    is_drifted: bool = False
    
    # Metadata
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    
    # Error history (last N samples)
    error_history: List[float] = field(default_factory=list)
    max_history: int = 1000
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            'device_id': self.device_id,
            'device_name': self.device_name,
            'device_type': self.device_type,
            'baseline_mean': float(self.baseline_mean),
            'baseline_std': float(self.baseline_std),
            'baseline_min': float(self.baseline_min),
            'baseline_max': float(self.baseline_max),
            'ema_mean': float(self.ema_mean),
            'ema_std': float(self.ema_std),
            'current_threshold': float(self.current_threshold),
            'sensitivity_k': self.sensitivity_k,
            'sample_count': self.sample_count,
            'anomaly_count': self.anomaly_count,
            'drift_score': float(self.drift_score),
            'is_drifted': self.is_drifted,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'error_history': self.error_history[-100:]
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'DeviceProfile':
        """Create from dictionary."""
        profile = cls(
            device_id=data['device_id'],
            device_name=data['device_name'],
            device_type=data.get('device_type', 'generic')
        )
        profile.baseline_mean = data.get('baseline_mean', 0.0)
        profile.baseline_std = data.get('baseline_std', 0.0)
        profile.baseline_min = data.get('baseline_min', 0.0)
        profile.baseline_max = data.get('baseline_max', 0.0)
        profile.ema_mean = data.get('ema_mean', 0.0)
        profile.ema_std = data.get('ema_std', 0.0)
        profile.current_threshold = data.get('current_threshold', 0.0)
        profile.sensitivity_k = data.get('sensitivity_k', 3.0)
        profile.sample_count = data.get('sample_count', 0)
        profile.anomaly_count = data.get('anomaly_count', 0)
        profile.drift_score = data.get('drift_score', 0.0)
        profile.is_drifted = data.get('is_drifted', False)
        profile.created_at = data.get('created_at', time.time())
        profile.updated_at = data.get('updated_at', time.time())
        profile.error_history = data.get('error_history', [])
        return profile


@dataclass
class DeviceConfig:
    """Configuration for a device."""
    device_id: str
    device_name: str
    device_type: str = "sensor"
    
    # Signal characteristics (simulated)
    base_amplitude: float = 1.0
    base_frequency: float = 1.0
    noise_level: float = 0.05
    offset: float = 0.0
    
    # Threshold parameters
    sensitivity_k: float = 3.0
    window_size: int = 100
    ema_alpha: float = 0.3
    
    # Anomaly propensity (0-1)
    anomaly_probability: float = 0.05


# =============================================================================
# Multi-Device Manager
# =============================================================================

class MultiDeviceManager:
    """
    Manages multiple devices with individual adaptive thresholds.
    
    Each device has its own:
    - AdaptiveThreshold instance
    - DeviceProfile for baseline tracking
    - Learning history
    """
    
    def __init__(
        self,
        default_window_size: int = 100,
        default_sensitivity_k: float = 3.0,
        default_ema_alpha: float = 0.3,
        drift_threshold: float = 0.5
    ):
        """
        Initialize multi-device manager.
        
        Args:
            default_window_size: Default window size for new devices
            default_sensitivity_k: Default sensitivity
            default_ema_alpha: Default EMA alpha
            drift_threshold: Threshold for drift detection
        """
        self.default_window_size = default_window_size
        self.default_sensitivity_k = default_sensitivity_k
        self.default_ema_alpha = default_ema_alpha
        self.drift_threshold = drift_threshold
        
        # Device storage
        self.devices: Dict[str, AdaptiveThreshold] = {}
        self.profiles: Dict[str, DeviceProfile] = {}
        self.configs: Dict[str, DeviceConfig] = {}
        
        # Global statistics
        self.total_samples = 0
        self.global_threshold = 0.0
        
        # Logging
        self.event_log: List[dict] = []
    
    def register_device(self, config: DeviceConfig) -> str:
        """
        Register a new device with the system.
        
        Args:
            config: Device configuration
            
        Returns:
            Device ID
        """
        device_id = config.device_id
        
        if device_id in self.devices:
            print(f"Device {device_id} already registered")
            return device_id
        
        # Create adaptive threshold for this device
        threshold = AdaptiveThreshold(
            window_size=config.window_size,
            sensitivity_k=config.sensitivity_k,
            ema_alpha=config.ema_alpha,
            decay_lambda=0.05,
            dynamic_window=True,
            base_learning_rate=config.ema_alpha,
            anomaly_learning_boost=0.2
        )
        
        # Store components
        self.devices[device_id] = threshold
        self.configs[device_id] = config
        
        # Create profile
        profile = DeviceProfile(
            device_id=device_id,
            device_name=config.device_name,
            device_type=config.device_type
        )
        self.profiles[device_id] = profile
        
        # Log event
        self._log_event("register", device_id, {"config": config.__dict__})
        
        print(f"✓ Registered device: {device_id} ({config.device_name})")
        
        return device_id
    
    def unregister_device(self, device_id: str):
        """Remove a device from the system."""
        if device_id in self.devices:
            del self.devices[device_id]
            del self.profiles[device_id]
            del self.configs[device_id]
            self._log_event("unregister", device_id, {})
            print(f"✓ Unregistered device: {device_id}")
    
    def process_device_data(
        self, 
        device_id: str, 
        sensor_data: np.ndarray,
        true_label: Optional[int] = None
    ) -> dict:
        """
        Process sensor data for a specific device.
        
        Args:
            device_id: Device identifier
            sensor_data: Sensor readings (normalized)
            true_label: Actual label (for evaluation)
            
        Returns:
            Dictionary with prediction results
        """
        if device_id not in self.devices:
            raise ValueError(f"Device {device_id} not registered")
        
        # Get device components
        threshold = self.devices[device_id]
        profile = self.profiles[device_id]
        config = self.configs[device_id]
        
        # Compute reconstruction error (simplified)
        # In real system, this would come from the autoencoder
        error = self._compute_error(sensor_data, config)
        
        # Detect anomaly
        is_anomaly = threshold.detect(error)
        
        # Update profile
        self._update_profile(profile, error, is_anomaly)
        
        # Check for drift
        self._check_drift(device_id)
        
        # Build result
        result = {
            'device_id': device_id,
            'device_name': config.device_name,
            'timestamp': time.time(),
            'sensor_data': sensor_data.tolist(),
            'error': float(error),
            'threshold': float(threshold.current_threshold),
            'is_anomaly': is_anomaly,
            'ema_mean': float(threshold.ema_mean),
            'ema_std': float(threshold.ema_std),
            'weighted_mean': float(threshold.weighted_mean),
            'weighted_std': float(threshold.weighted_std),
            'window_size': threshold.window_size,
            'current_alpha': float(threshold.current_alpha),
            'drift_score': float(profile.drift_score),
            'is_drifted': profile.is_drifted,
            'true_label': true_label
        }
        
        # Update global stats
        self.total_samples += 1
        
        return result
    
    def _compute_error(
        self, 
        sensor_data: np.ndarray, 
        config: DeviceConfig
    ) -> float:
        """
        Compute reconstruction error based on device characteristics.
        
        In a real system, this would use the autoencoder model.
        Here we simulate based on device profile.
        """
        # Simulate error based on device characteristics
        base_error = np.mean(np.abs(sensor_data - sensor_data.mean()))
        
        # Add device-specific noise
        noise = np.random.normal(0, config.noise_level)
        
        error = base_error + abs(noise)
        
        return float(error)
    
    def _update_profile(
        self, 
        profile: DeviceProfile, 
        error: float, 
        is_anomaly: bool
    ):
        """Update device profile with new error."""
        profile.sample_count += 1
        if is_anomaly:
            profile.anomaly_count += 1
        
        # Update error history
        profile.error_history.append(error)
        if len(profile.error_history) > profile.max_history:
            profile.error_history.pop(0)
        
        # Update baseline (moving average)
        if profile.sample_count == 1:
            profile.baseline_mean = error
            profile.baseline_std = 0.01
        else:
            alpha = 0.01  # Slow adaptation for baseline
            profile.baseline_mean = (
                alpha * error + 
                (1 - alpha) * profile.baseline_mean
            )
            # Update std
            if profile.sample_count > 10:
                recent_errors = profile.error_history[-100:]
                profile.baseline_std = np.std(recent_errors)
        
        # Update bounds
        profile.baseline_min = min(profile.baseline_min, error) if profile.sample_count > 1 else error
        profile.baseline_max = max(profile.baseline_max, error) if profile.sample_count > 1 else error
        
        profile.updated_at = time.time()
    
    def _check_drift(self, device_id: str):
        """Check for concept drift in device behavior."""
        profile = self.profiles[device_id]
        threshold = self.devices[device_id]
        
        if profile.sample_count < 50:
            return
        
        # Compute drift score (deviation from baseline)
        recent_mean = np.mean(profile.error_history[-50:])
        baseline_mean = profile.baseline_mean
        
        if profile.baseline_std > 0:
            drift = abs(recent_mean - baseline_mean) / profile.baseline_std
        else:
            drift = 0.0
        
        profile.drift_score = drift
        profile.is_drifted = drift > self.drift_threshold
        
        if profile.is_drifted:
            self._log_event("drift_detected", device_id, {
                'drift_score': drift,
                'baseline_mean': baseline_mean,
                'recent_mean': recent_mean
            })
    
    def _log_event(self, event_type: str, device_id: str, data: dict):
        """Log system event."""
        event = {
            'timestamp': time.time(),
            'event_type': event_type,
            'device_id': device_id,
            'data': data
        }
        self.event_log.append(event)
        
        # Keep only last 1000 events
        if len(self.event_log) > 1000:
            self.event_log = self.event_log[-1000:]
    
    def get_device_status(self, device_id: str) -> dict:
        """Get detailed status for a device."""
        if device_id not in self.devices:
            return {"error": f"Device {device_id} not found"}
        
        threshold = self.devices[device_id]
        profile = self.profiles[device_id]
        config = self.configs[device_id]
        
        return {
            'device_id': device_id,
            'device_name': config.device_name,
            'device_type': config.device_type,
            'sample_count': profile.sample_count,
            'anomaly_count': profile.anomaly_count,
            'anomaly_rate': profile.anomaly_count / max(profile.sample_count, 1),
            'current_threshold': float(threshold.current_threshold),
            'baseline_mean': float(profile.baseline_mean),
            'baseline_std': float(profile.baseline_std),
            'ema_mean': float(threshold.ema_mean),
            'ema_std': float(threshold.ema_std),
            'drift_score': float(profile.drift_score),
            'is_drifted': profile.is_drifted,
            'window_size': threshold.window_size,
            'current_alpha': float(threshold.current_alpha)
        }
    
    def get_all_devices_status(self) -> List[dict]:
        """Get status for all devices."""
        return [self.get_device_status(did) for did in self.devices.keys()]
    
    def compare_devices(self) -> dict:
        """Compare metrics across all devices."""
        if not self.devices:
            return {}
        
        statuses = self.get_all_devices_status()
        
        comparison = {
            'device_count': len(statuses),
            'total_samples': self.total_samples,
            'devices': {}
        }
        
        for status in statuses:
            did = status['device_id']
            comparison['devices'][did] = {
                'name': status['device_name'],
                'samples': status['sample_count'],
                'anomaly_rate': status['anomaly_rate'],
                'threshold': status['current_threshold'],
                'baseline_mean': status['baseline_mean'],
                'drift_score': status['drift_score'],
                'is_drifted': status['is_drifted']
            }
        
        # Compute averages
        if statuses:
            comparison['avg_anomaly_rate'] = np.mean([
                s['anomaly_rate'] for s in statuses
            ])
            comparison['avg_threshold'] = np.mean([
                s['current_threshold'] for s in statuses
            ])
            comparison['avg_drift_score'] = np.mean([
                s['drift_score'] for s in statuses
            ])
        
        return comparison
    
    def save_state(self, filepath: str):
        """Save all device states to file."""
        state = {
            'default_window_size': self.default_window_size,
            'default_sensitivity_k': self.default_sensitivity_k,
            'default_ema_alpha': self.default_ema_alpha,
            'drift_threshold': self.drift_threshold,
            'total_samples': self.total_samples,
            'devices': {}
        }
        
        for device_id in self.devices:
            state['devices'][device_id] = {
                'config': self.configs[device_id].__dict__,
                'profile': self.profiles[device_id].to_dict(),
                'threshold_state': {
                    'window_size': self.devices[device_id].window_size,
                    'current_threshold': float(self.devices[device_id].current_threshold),
                    'ema_mean': float(self.devices[device_id].ema_mean),
                    'ema_std': float(self.devices[device_id].ema_std),
                    'weighted_mean': float(self.devices[device_id].weighted_mean),
                    'weighted_std': float(self.devices[device_id].weighted_std)
                }
            }
        
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2)
        
        print(f"State saved to {filepath}")
    
    def load_state(self, filepath: str):
        """Load device states from file."""
        with open(filepath, 'r') as f:
            state = json.load(f)
        
        self.default_window_size = state['default_window_size']
        self.default_sensitivity_k = state['default_sensitivity_k']
        self.default_ema_alpha = state['default_ema_alpha']
        self.drift_threshold = state['drift_threshold']
        self.total_samples = state['total_samples']
        
        for device_id, device_state in state['devices'].items():
            config_data = device_state['config']
            config = DeviceConfig(**config_data)
            self.register_device(config)
            
            # Load profile
            self.profiles[device_id] = DeviceProfile.from_dict(
                device_state['profile']
            )
            
            # Load threshold state
            thresh_state = device_state['threshold_state']
            self.devices[device_id].current_threshold = thresh_state['current_threshold']
            self.devices[device_id].ema_mean = thresh_state['ema_mean']
            self.devices[device_id].ema_std = thresh_state['ema_std']
            self.devices[device_id].weighted_mean = thresh_state['weighted_mean']
            self.devices[device_id].weighted_std = thresh_state['weighted_std']
        
        print(f"State loaded from {filepath}")


# =============================================================================
# Simulation
# =============================================================================

def create_device_configs() -> List[DeviceConfig]:
    """
    Create configurations for 3 devices with different characteristics.
    
    Device 1: Low noise, stable operation (e.g., precision sensor)
    Device 2: Medium noise, moderate variation (e.g., industrial sensor)
    Device 3: High noise, variable operation (e.g., harsh environment)
    """
    configs = [
        # Device 1: Precision sensor - low noise, stable
        DeviceConfig(
            device_id="DEV001",
            device_name="Precision Vibration Sensor",
            device_type="vibration",
            base_amplitude=0.5,
            base_frequency=1.0,
            noise_level=0.02,
            offset=0.0,
            sensitivity_k=2.5,  # More sensitive
            window_size=80,
            ema_alpha=0.2,
            anomaly_probability=0.03
        ),
        # Device 2: Industrial sensor - medium noise
        DeviceConfig(
            device_id="DEV002",
            device_name="Industrial Temperature Sensor",
            device_type="temperature",
            base_amplitude=1.0,
            base_frequency=0.5,
            noise_level=0.05,
            offset=50.0,
            sensitivity_k=3.0,  # Standard
            window_size=100,
            ema_alpha=0.3,
            anomaly_probability=0.05
        ),
        # Device 3: Harsh environment sensor - high noise
        DeviceConfig(
            device_id="DEV003",
            device_name="Heavy Machinery Current Sensor",
            device_type="current",
            base_amplitude=2.0,
            base_frequency=2.0,
            noise_level=0.1,
            offset=2.0,
            sensitivity_k=3.5,  # Less sensitive
            window_size=120,
            ema_alpha=0.4,
            anomaly_probability=0.08
        )
    ]
    
    return configs


def simulate_multi_device():
    """Run multi-device simulation."""
    print("=" * 70)
    print("  Multi-Device Fault Prediction Simulation")
    print("=" * 70)
    
    # Create manager
    manager = MultiDeviceManager(
        default_window_size=100,
        default_sensitivity_k=3.0,
        drift_threshold=0.5
    )
    
    # Register devices
    print("\n1. Registering devices...")
    configs = create_device_configs()
    for config in configs:
        manager.register_device(config)
    
    # Run simulation
    print("\n2. Running simulation...")
    print("-" * 70)
    print(f"{'Device':<10} {'Sample':<8} {'Error':<12} {'Threshold':<12} {'Status':<15}")
    print("-" * 70)
    
    n_samples = 100
    
    for sample_idx in range(n_samples):
        for config in configs:
            # Generate simulated sensor data
            t = sample_idx * 0.1
            
            # Generate based on device characteristics
            if config.device_type == "vibration":
                data = np.array([
                    config.base_amplitude * np.sin(config.base_frequency * t) +
                    np.random.normal(0, config.noise_level)
                ])
            elif config.device_type == "temperature":
                data = np.array([
                    config.offset + 
                    config.base_amplitude * np.sin(config.base_frequency * t) +
                    np.random.normal(0, config.noise_level)
                ])
            else:  # current
                data = np.array([
                    config.offset + 
                    config.base_amplitude * np.sin(config.base_frequency * t) +
                    np.random.normal(0, config.noise_level)
                ])
            
            # Inject occasional anomalies
            if np.random.random() < config.anomaly_probability:
                data += config.base_amplitude * 2 * np.random.randn()
            
            # Normalize to [0, 1]
            data = (data - data.min()) / (data.max() - data.min() + 1e-10)
            
            # Process
            result = manager.process_device_data(config.device_id, data)
            
            # Print sample output
            if sample_idx % 20 == 0 or result['is_anomaly']:
                status_str = "⚠ ANOMALY" if result['is_anomaly'] else "✓ Normal"
                print(f"{config.device_id:<10} {sample_idx:<8} "
                      f"{result['error']:<12.6f} {result['threshold']:<12.6f} "
                      f"{status_str:<15}")
    
    # Summary
    print("\n" + "=" * 70)
    print("  Device Comparison Summary")
    print("=" * 70)
    
    comparison = manager.compare_devices()
    
    print(f"\n{'Device ID':<10} {'Name':<30} {'Samples':<10} {'Anomaly %':<12} {'Threshold':<12}")
    print("-" * 80)
    
    for did, info in comparison['devices'].items():
        print(f"{did:<10} {info['name']:<30} {info['samples']:<10} "
              f"{info['anomaly_rate']:<12.2%} {info['threshold']:<12.6f}")
    
    print("-" * 80)
    print(f"{'TOTAL':<10} {'':<30} {comparison['total_samples']:<10} "
          f"{comparison['avg_anomaly_rate']:<12.2%} {comparison['avg_threshold']:<12.6f}")
    
    # Device status details
    print("\n" + "=" * 70)
    print("  Detailed Device Status")
    print("=" * 70)
    
    for device_id in manager.devices:
        status = manager.get_device_status(device_id)
        print(f"\n{status['device_name']} ({device_id}):")
        print(f"  Samples: {status['sample_count']}, Anomalies: {status['anomaly_count']}")
        print(f"  Threshold: {status['current_threshold']:.6f}")
        print(f"  Baseline: μ={status['baseline_mean']:.6f}, σ={status['baseline_std']:.6f}")
        print(f"  EMA: μ={status['ema_mean']:.6f}, σ={status['ema_std']:.6f}")
        print(f"  Drift Score: {status['drift_score']:.4f}, Drifted: {status['is_drifted']}")
        print(f"  Window Size: {status['window_size']}, α: {status['current_alpha']:.3f}")
    
    print("\n" + "=" * 70)
    print("  Simulation Complete!")
    print("=" * 70)
    
    return manager


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    manager = simulate_multi_device()
    
    # Save state
    manager.save_state("data/multi_device_state.json")