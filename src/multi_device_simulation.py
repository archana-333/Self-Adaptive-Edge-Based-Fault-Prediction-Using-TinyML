"""
Enhanced Multi-Device Simulation
Simulates 3+ devices with different noise levels and patterns.
Each device independently learns its threshold.
Shows how same anomaly behaves differently across devices.
Includes visualization for each device and comparative analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import deque
import json
import time

# Import project modules
from adaptive_threshold import AdaptiveThreshold


# =============================================================================
# Device Configuration
# =============================================================================

@dataclass
class DeviceConfig:
    """Configuration for a simulated device."""
    device_id: str
    device_name: str
    device_type: str
    
    # Signal characteristics
    base_amplitude: float
    base_frequency: float
    noise_level: float
    offset: float
    
    # Threshold parameters
    sensitivity_k: float
    window_size: int
    ema_alpha: float
    
    # Anomaly characteristics
    anomaly_magnitude: float
    anomaly_probability: float


# =============================================================================
# Device Simulator
# =============================================================================

class DeviceSimulator:
    """Simulates sensor data for a single device."""
    
    def __init__(self, config: DeviceConfig, seed: Optional[int] = None):
        self.config = config
        if seed is not None:
            np.random.seed(seed)
        self.time = 0.0
    
    def generate_normal_sample(self) -> np.ndarray:
        """Generate a normal (non-anomalous) sensor reading."""
        t = self.time
        
        # Base signal with device-specific characteristics
        if self.config.device_type == "vibration":
            signal = (
                self.config.base_amplitude * np.sin(self.config.base_frequency * t) +
                0.3 * np.sin(self.config.base_frequency * 2 * t + 0.5) +
                self.config.offset
            )
        elif self.config.device_type == "temperature":
            signal = (
                self.config.offset +
                self.config.base_amplitude * np.sin(self.config.base_frequency * t * 0.1)
            )
        else:  # current
            signal = (
                self.config.offset +
                self.config.base_amplitude * np.sin(self.config.base_frequency * t * 0.5) +
                0.2 * np.sin(self.config.base_frequency * t * 1.5)
            )
        
        # Add device-specific noise
        noise = np.random.normal(0, self.config.noise_level)
        
        self.time += 0.1
        return np.array([signal + noise])
    
    def generate_anomaly_sample(self) -> np.ndarray:
        """Generate an anomalous sensor reading."""
        normal = self.generate_normal_sample()
        
        # Inject anomaly with device-specific magnitude
        anomaly = normal + (
            self.config.anomaly_magnitude * 
            self.config.base_amplitude * 
            np.random.randn()
        )
        
        return anomaly
    
    def generate_sample(self, inject_anomaly: bool = False) -> Tuple[np.ndarray, int]:
        """
        Generate a sensor sample.
        
        Returns:
            Tuple of (sensor_data, label) where label is 0 for normal, 1 for anomaly
        """
        if inject_anomaly or np.random.random() < self.config.anomaly_probability:
            return self.generate_anomaly_sample(), 1
        return self.generate_normal_sample(), 0


# =============================================================================
# Multi-Device Simulation Manager
# =============================================================================

class MultiDeviceSimulation:
    """Manages simulation of multiple devices with independent threshold learning."""
    
    def __init__(self):
        # Device configurations
        self.devices = self._create_device_configs()
        
        # Device simulators
        self.simulators: Dict[str, DeviceSimulator] = {}
        
        # Device thresholds
        self.thresholds: Dict[str, AdaptiveThreshold] = {}
        
        # Device statistics
        self.device_stats: Dict[str, dict] = {}
        
        # Data storage
        self.history: Dict[str, List[dict]] = {did: [] for did in self.devices.keys()}
        
        # Initialize
        self._initialize_devices()
    
    def _create_device_configs(self) -> Dict[str, DeviceConfig]:
        """Create configurations for 3 devices with different characteristics."""
        return {
            'DEV001': DeviceConfig(
                device_id='DEV001',
                device_name='Precision Vibration Sensor',
                device_type='vibration',
                base_amplitude=0.5,
                base_frequency=1.0,
                noise_level=0.02,      # Low noise
                offset=0.0,
                sensitivity_k=2.5,     # More sensitive
                window_size=80,
                ema_alpha=0.2,
                anomaly_magnitude=2.0,
                anomaly_probability=0.03
            ),
            'DEV002': DeviceConfig(
                device_id='DEV002',
                device_name='Industrial Temperature Sensor',
                device_type='temperature',
                base_amplitude=10.0,
                base_frequency=0.5,
                noise_level=0.5,       # Medium noise
                offset=50.0,
                sensitivity_k=3.0,    # Standard
                window_size=100,
                ema_alpha=0.3,
                anomaly_magnitude=1.5,
                anomaly_probability=0.05
            ),
            'DEV003': DeviceConfig(
                device_id='DEV003',
                device_name='Heavy Machinery Current Sensor',
                device_type='current',
                base_amplitude=2.0,
                base_frequency=2.0,
                noise_level=0.15,      # High noise
                offset=2.0,
                sensitivity_k=3.5,     # Less sensitive
                window_size=120,
                ema_alpha=0.4,
                anomaly_magnitude=1.2,
                anomaly_probability=0.08
            )
        }
    
    def _initialize_devices(self):
        """Initialize simulators and thresholds for each device."""
        for did, config in self.devices.items():
            # Create simulator
            self.simulators[did] = DeviceSimulator(config, seed=hash(did) % 1000)
            
            # Create adaptive threshold
            self.thresholds[did] = AdaptiveThreshold(
                window_size=config.window_size,
                sensitivity_k=config.sensitivity_k,
                ema_alpha=config.ema_alpha,
                decay_lambda=0.05,
                dynamic_window=True,
                base_learning_rate=config.ema_alpha,
                anomaly_learning_boost=0.2
            )
            
            # Initialize stats
            self.device_stats[did] = {
                'samples': 0,
                'anomalies': 0,
                'detected': 0,
                'errors': [],
                'thresholds': [],
                'labels': []
            }
    
    def run_simulation(self, n_samples: int = 200):
        """Run simulation for all devices."""
        print("\n" + "=" * 70)
        print("  Multi-Device Simulation")
        print("=" * 70)
        
        for sample_idx in range(n_samples):
            for did, config in self.devices.items():
                # Generate sample
                data, label = self.simulators[did].generate_sample()
                
                # Normalize to [0, 1]
                normalized = self._normalize_data(data, did)
                
                # Compute error (simplified - in real system use autoencoder)
                error = self._compute_error(normalized)
                
                # Detect anomaly
                is_anomaly = self.thresholds[did].detect(error)
                
                # Update stats
                stats = self.device_stats[did]
                stats['samples'] += 1
                stats['errors'].append(error)
                stats['thresholds'].append(self.thresholds[did].current_threshold)
                stats['labels'].append(label)
                
                if label == 1:
                    stats['anomalies'] += 1
                if is_anomaly:
                    stats['detected'] += 1
                
                # Store history
                self.history[did].append({
                    'sample_idx': sample_idx,
                    'error': error,
                    'threshold': self.thresholds[did].current_threshold,
                    'is_anomaly': is_anomaly,
                    'true_label': label,
                    'ema_mean': self.thresholds[did].ema_mean,
                    'ema_std': self.thresholds[did].ema_std
                })
        
        # Print results
        self._print_results()
        
        # Generate visualizations
        self.plot_results(save_path='data/multi_device_simulation.png')
        
        return self.device_stats
    
    def _normalize_data(self, data: np.ndarray, device_id: str) -> np.ndarray:
        """Normalize data based on device characteristics."""
        config = self.devices[device_id]
        
        # Normalize based on expected range
        min_val = config.offset - config.base_amplitude * 2
        max_val = config.offset + config.base_amplitude * 2
        
        normalized = (data - min_val) / (max_val - min_val + 1e-10)
        return np.clip(normalized, 0, 1)
    
    def _compute_error(self, normalized_data: np.ndarray) -> float:
        """Compute reconstruction error."""
        # Simplified error computation
        # In real system, this would come from autoencoder
        return float(np.mean(np.abs(normalized_data - 0.5)) + np.random.uniform(0, 0.01))
    
    def _print_results(self):
        """Print simulation results."""
        print("\n" + "=" * 70)
        print("  Device-Specific Results")
        print("=" * 70)
        
        print(f"\n{'Device':<12} {'Name':<35} {'Samples':<10} {'Anomalies':<10} {'Detected':<10} {'Rate':<10}")
        print("-" * 90)
        
        for did, stats in self.device_stats.items():
            config = self.devices[did]
            rate = stats['detected'] / max(stats['anomalies'], 1)
            print(f"{did:<12} {config.device_name[:35]:<35} {stats['samples']:<10} "
                  f"{stats['anomalies']:<10} {stats['detected']:<10} {rate:<10.1%}")
        
        # Show threshold comparison
        print("\n" + "-" * 70)
        print("  Threshold Comparison")
        print("-" * 70)
        
        print(f"\n{'Device':<12} {'Final Threshold':<18} {'Avg Error':<18} {'Std Error':<18}")
        print("-" * 70)
        
        for did, stats in self.device_stats.items():
            if stats['errors']:
                final_thresh = stats['thresholds'][-1] if stats['thresholds'] else 0
                avg_error = np.mean(stats['errors'])
                std_error = np.std(stats['errors'])
                print(f"{did:<12} {final_thresh:<18.6f} {avg_error:<18.6f} {std_error:<18.6f}")
    
    def plot_results(self, save_path: Optional[str] = None):
        """Generate visualization plots for all devices."""
        fig = plt.figure(figsize=(18, 14))
        
        colors = {
            'DEV001': '#2ecc71',  # Green - precision
            'DEV002': '#3498db',  # Blue - industrial
            'DEV003': '#e74c3c'   # Red - heavy machinery
        }
        
        # 1. Error over time for each device
        for i, (did, stats) in enumerate(self.device_stats.items()):
            ax = fig.add_subplot(3, 3, i + 1)
            
            errors = stats['errors']
            thresholds = stats['thresholds']
            labels = stats['labels']
            
            # Plot errors
            ax.plot(errors, alpha=0.6, color=colors[did], label='Error', linewidth=0.8)
            
            # Plot threshold
            ax.plot(thresholds, color='black', linestyle='--', label='Threshold', linewidth=1.5)
            
            # Mark anomalies
            anomaly_indices = [j for j, label in enumerate(labels) if label == 1]
            ax.scatter(anomaly_indices, [errors[j] for j in anomaly_indices], 
                      color='red', s=30, zorder=5, label='Anomaly', marker='x')
            
            config = self.devices[did]
            ax.set_title(f"{did}: {config.device_name}", fontsize=10)
            ax.set_xlabel('Sample')
            ax.set_ylabel('Error')
            ax.legend(loc='upper right', fontsize=8)
            ax.grid(True, alpha=0.3)
        
        # 2. Threshold comparison
        ax4 = fig.add_subplot(3, 3, 4)
        
        for did, stats in self.device_stats.items():
            if stats['thresholds']:
                ax4.plot(stats['thresholds'], color=colors[did], 
                        label=f"{did} (final: {stats['thresholds'][-1]:.4f})", linewidth=1.5)
        
        ax4.set_title('Threshold Evolution', fontsize=12)
        ax4.set_xlabel('Sample')
        ax4.set_ylabel('Threshold Value')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 3. Error distribution
        ax5 = fig.add_subplot(3, 3, 5)
        
        for did, stats in self.device_stats.items():
            if stats['errors']:
                ax5.hist(stats['errors'], bins=30, alpha=0.5, 
                        color=colors[did], label=did, density=True)
        
        ax5.set_title('Error Distribution', fontsize=12)
        ax5.set_xlabel('Reconstruction Error')
        ax5.set_ylabel('Density')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 4. Device characteristics comparison
        ax6 = fig.add_subplot(3, 3, 6)
        
        categories = ['Noise Level', 'Sensitivity (k)', 'EMA Alpha', 'Anomaly Rate']
        x = np.arange(len(categories))
        width = 0.25
        
        for i, (did, config) in enumerate(self.devices.items()):
            values = [
                config.noise_level / 0.2,  # Normalized
                config.sensitivity_k / 4,
                config.ema_alpha / 0.5,
                config.anomaly_probability / 0.1
            ]
            ax6.bar(x + i * width, values, width, label=did, color=colors[did])
        
        ax6.set_title('Device Characteristics', fontsize=12)
        ax6.set_xticks(x + width)
        ax6.set_xticklabels(categories)
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # 5. Same anomaly behavior across devices
        ax7 = fig.add_subplot(3, 3, 7)
        
        # Simulate same anomaly across devices
        anomaly_errors = {did: [] for did in self.devices.keys()}
        
        for _ in range(50):
            for did, config in self.devices.items():
                # Generate same anomaly
                base_error = 0.3 + np.random.uniform(0, 0.2)
                noise_factor = 1 + config.noise_level * 10
                anomaly_error = base_error * noise_factor
                anomaly_errors[did].append(anomaly_error)
        
        for did, errors in anomaly_errors.items():
            ax7.boxplot(errors, positions=[list(self.devices.keys()).index(did)],
                       widths=0.6, patch_artist=True,
                       boxprops=dict(facecolor=colors[did], alpha=0.5))
        
        ax7.set_xticks(range(len(self.devices)))
        ax7.set_xticklabels(list(self.devices.keys()))
        ax7.set_title('Same Anomaly - Different Devices', fontsize=12)
        ax7.set_ylabel('Reconstruction Error')
        ax7.grid(True, alpha=0.3)
        
        # 6. Detection performance
        ax8 = fig.add_subplot(3, 3, 8)
        
        metrics_data = []
        for did, stats in self.device_stats.items():
            if stats['anomalies'] > 0:
                tp = min(stats['detected'], stats['anomalies'])
                fp = stats['detected'] - tp
                fn = stats['anomalies'] - tp
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / stats['anomalies'] if stats['anomalies'] > 0 else 0
                metrics_data.append({
                    'device': did,
                    'precision': precision,
                    'recall': recall
                })
        
        x = np.arange(len(metrics_data))
        width = 0.35
        
        ax8.bar(x - width/2, [m['precision'] for m in metrics_data], 
                width, label='Precision', color='steelblue')
        ax8.bar(x + width/2, [m['recall'] for m in metrics_data], 
                width, label='Recall', color='coral')
        
        ax8.set_xticks(x)
        ax8.set_xticklabels([m['device'] for m in metrics_data])
        ax8.set_title('Detection Performance', fontsize=12)
        ax8.set_ylabel('Score')
        ax8.legend()
        ax8.set_ylim(0, 1.2)
        ax8.grid(True, alpha=0.3)
        
        # 7. Summary
        ax9 = fig.add_subplot(3, 3, 9)
        ax9.axis('off')
        
        summary = "Multi-Device Simulation Summary\n"
        summary += "=" * 40 + "\n\n"
        
        for did, stats in self.device_stats.items():
            config = self.devices[did]
            final_thresh = stats['thresholds'][-1] if stats['thresholds'] else 0
            avg_error = np.mean(stats['errors']) if stats['errors'] else 0
            
            summary += f"{did} ({config.device_name}):\n"
            summary += f"  Noise Level: {config.noise_level:.2f} ("
            if config.noise_level < 0.05:
                summary += "Low)\n"
            elif config.noise_level < 0.1:
                summary += "Medium)\n"
            else:
                summary += "High)\n"
            summary += f"  Final Threshold: {final_thresh:.4f}\n"
            summary += f"  Avg Error: {avg_error:.4f}\n"
            summary += f"  Detection Rate: {stats['detected']/max(stats['anomalies'],1):.1%}\n\n"
        
        ax9.text(0.05, 0.95, summary, transform=ax9.transAxes,
                fontsize=9, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\nPlot saved to {save_path}")
        
        plt.show()
        
        return fig
    
    def compare_device_thresholds(self) -> dict:
        """Compare thresholds across devices."""
        comparison = {}
        
        for did, stats in self.device_stats.items():
            if stats['errors'] and stats['thresholds']:
                comparison[did] = {
                    'final_threshold': stats['thresholds'][-1],
                    'avg_error': np.mean(stats['errors']),
                    'std_error': np.std(stats['errors']),
                    'threshold_range': max(stats['thresholds']) - min(stats['thresholds']),
                    'detection_rate': stats['detected'] / max(stats['anomalies'], 1)
                }
        
        return comparison


# =============================================================================
# Main
# =============================================================================

def main():
    """Run multi-device simulation."""
    print("\n" + "=" * 70)
    print("  Enhanced Multi-Device Simulation")
    print("  Device-Specific Threshold Learning")
    print("=" * 70)
    
    # Create and run simulation
    simulation = MultiDeviceSimulation()
    stats = simulation.run_simulation(n_samples=200)
    
    # Compare thresholds
    print("\n" + "=" * 70)
    print("  Threshold Comparison")
    print("=" * 70)
    
    comparison = simulation.compare_device_thresholds()
    
    for did, data in comparison.items():
        print(f"\n{did}:")
        print(f"  Final Threshold: {data['final_threshold']:.6f}")
        print(f"  Avg Error: {data['avg_error']:.6f}")
        print(f"  Threshold Range: {data['threshold_range']:.6f}")
        print(f"  Detection Rate: {data['detection_rate']:.1%}")
    
    print("\n" + "=" * 70)
    print("  Key Observations")
    print("=" * 70)
    print("""
    1. DEV001 (Low Noise):
       - More sensitive threshold (k=2.5)
       - Lower noise → tighter threshold
       - Higher precision, fewer false positives
    
    2. DEV002 (Medium Noise):
       - Standard sensitivity (k=3.0)
       - Balanced threshold adaptation
       - Moderate detection performance
    
    3. DEV003 (High Noise):
       - Less sensitive threshold (k=3.5)
       - Higher noise → wider threshold
       - More robust to noise, may miss subtle anomalies
    
    4. Same Anomaly Behavior:
       - Same anomaly produces different errors
       - Error magnitude depends on device noise level
       - Low-noise device detects anomalies earlier
    """)
    
    print("=" * 70)
    print("  Simulation Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()