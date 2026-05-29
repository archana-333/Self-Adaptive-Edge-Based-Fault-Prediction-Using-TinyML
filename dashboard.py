"""
Streamlit Dashboard for Fault Prediction System
Interactive visualization of real-time anomaly detection and threshold adaptation
"""

import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px

# Import project modules
import sys
sys.path.insert(0, 'src')
from simulate_data import SensorDataSimulator
from train_autoencoder import AutoencoderModel
from adaptive_threshold import AdaptiveThreshold
from utils import min_max_normalize, moving_average_filter
from inference_demo import FaultPredictionSystem

# Page configuration
st.set_page_config(
    page_title="Fault Prediction System Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .anomaly {
        background-color: #ffcccc;
        padding: 10px;
        border-radius: 5px;
    }
    .normal {
        background-color: #ccffcc;
        padding: 10px;
        border-radius: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# Session State Initialization
# ============================================================================

if 'system_trained' not in st.session_state:
    st.session_state.system_trained = False
    st.session_state.system = None
    st.session_state.simulation_history = []

# ============================================================================
# Header
# ============================================================================

st.title("🔍 Self-Adaptive Edge-Based Fault Prediction System")
st.markdown("Real-time anomaly detection with dynamic thresholding")

# ============================================================================
# Sidebar - Controls
# ============================================================================

with st.sidebar:
    st.header("⚙️ Control Panel")
    
    # Tabs in sidebar
    control_tab = st.radio(
        "Select Operation",
        ["🏋️ Train System", "🎯 Run Simulation", "📊 Analytics", "📈 Multi-Device"]
    )

# ============================================================================
# Tab 1: Train System
# ============================================================================

if control_tab == "🏋️ Train System":
    st.header("System Training")
    
    col1, col2 = st.columns(2)
    
    with col1:
        n_samples = st.slider("Training Samples", 500, 3000, 1000, step=100)
        epochs = st.slider("Training Epochs", 10, 100, 50, step=10)
    
    with col2:
        encoding_dim = st.slider("Encoding Dimension", 1, 16, 2)
        sensitivity_k = st.slider("Sensitivity (k)", 1.0, 5.0, 3.0, step=0.1)
    
    if st.button("🚀 Train System", use_container_width=True):
        with st.spinner("Training in progress..."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Create system
            system = FaultPredictionSystem(
                input_dim=3,
                encoding_dim=encoding_dim,
                window_size=100,
                sensitivity_k=sensitivity_k
            )
            
            # Train
            try:
                status_text.text("Generating training data...")
                progress_bar.progress(20)
                
                status_text.text("Normalizing and filtering...")
                progress_bar.progress(40)
                
                status_text.text("Training autoencoder...")
                progress_bar.progress(60)
                
                system.train(n_samples=n_samples, epochs=epochs)
                
                progress_bar.progress(90)
                status_text.text("Finalizing...")
                progress_bar.progress(100)
                
                st.session_state.system_trained = True
                st.session_state.system = system
                
                st.success("✅ System training complete!")
                
                # Show training stats
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Training Samples", f"{n_samples:,}")
                with col2:
                    st.metric("Epochs", epochs)
                with col3:
                    st.metric("Sensitivity (k)", f"{sensitivity_k:.1f}")
                with col4:
                    st.metric("Status", "✅ Ready")
                
                # Save system state
                st.info("💾 System ready for simulation. Go to 'Run Simulation' tab.")
                
            except Exception as e:
                st.error(f"❌ Training failed: {str(e)}")

# ============================================================================
# Tab 2: Run Simulation
# ============================================================================

elif control_tab == "🎯 Run Simulation":
    st.header("Real-Time Simulation")
    
    if not st.session_state.system_trained:
        st.warning("⚠️ Please train the system first in the 'Train System' tab")
    else:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            n_sim_samples = st.slider("Simulation Samples", 10, 500, 100, step=10)
        with col2:
            anomaly_ratio = st.slider("Anomaly Ratio", 0.0, 0.5, 0.1, step=0.05)
        with col3:
            speed = st.select_slider("Speed", ["Slow", "Normal", "Fast"], value="Normal")
        
        delay_map = {"Slow": 0.2, "Normal": 0.1, "Fast": 0.01}
        delay = delay_map[speed]
        
        if st.button("▶️ Start Simulation", use_container_width=True):
            system = st.session_state.system
            
            # Containers for live updates
            progress_container = st.container()
            metrics_container = st.container()
            charts_container = st.container()
            
            # Generate test data
            X_test, y_test = system.simulator.generate_dataset(
                n_samples=n_sim_samples,
                anomaly_ratio=anomaly_ratio
            )
            
            # Storage for results
            results = {
                'errors': [],
                'thresholds': [],
                'predictions': [],
                'actuals': [],
                'samples': []
            }
            
            tp = fp = tn = fn = 0
            
            with progress_container:
                progress_bar = st.progress(0)
                status_text = st.empty()
            
            with metrics_container:
                metric_cols = st.columns(5)
                metric_displays = {
                    'tp': metric_cols[0].empty(),
                    'fp': metric_cols[1].empty(),
                    'tn': metric_cols[2].empty(),
                    'fn': metric_cols[3].empty(),
                    'accuracy': metric_cols[4].empty()
                }
            
            with charts_container:
                chart_col1, chart_col2 = st.columns(2)
                chart_displays = {
                    'error_plot': chart_col1.empty(),
                    'confusion': chart_col2.empty()
                }
            
            # Run simulation
            for i in range(n_sim_samples):
                result = system.predict(X_test[i])
                
                # Track metrics
                if result['is_anomaly'] and y_test[i] == 1:
                    tp += 1
                elif result['is_anomaly'] and y_test[i] == 0:
                    fp += 1
                elif not result['is_anomaly'] and y_test[i] == 0:
                    tn += 1
                else:
                    fn += 1
                
                # Store results
                results['errors'].append(result['error'])
                results['thresholds'].append(result['threshold'])
                results['predictions'].append(1 if result['is_anomaly'] else 0)
                results['actuals'].append(y_test[i])
                results['samples'].append(i)
                
                # Update progress
                progress = (i + 1) / n_sim_samples
                progress_bar.progress(progress)
                status_text.text(f"Processing sample {i+1}/{n_sim_samples}")
                
                # Update metrics
                accuracy = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0
                metric_displays['tp'].metric("True Positives", tp)
                metric_displays['fp'].metric("False Positives", fp)
                metric_displays['tn'].metric("True Negatives", tn)
                metric_displays['fn'].metric("False Negatives", fn)
                metric_displays['accuracy'].metric("Accuracy", f"{accuracy:.2%}")
                
                # Update error plot
                if i % 5 == 0 or i == n_sim_samples - 1:
                    fig, ax = plt.subplots(figsize=(10, 4))
                    ax.plot(results['samples'], results['errors'], 'b-', alpha=0.7, label='Error')
                    ax.plot(results['samples'], results['thresholds'], 'r-', linewidth=2, label='Threshold')
                    for j, (pred, actual) in enumerate(zip(results['predictions'], results['actuals'])):
                        if pred == 1:
                            ax.axvline(x=j, color='red', alpha=0.3, linewidth=1)
                    ax.set_xlabel('Sample')
                    ax.set_ylabel('Value')
                    ax.set_title('Reconstruction Error vs Adaptive Threshold')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    chart_displays['error_plot'].pyplot(fig)
                    plt.close()
                
                time.sleep(delay)
            
            # Final results
            st.success("✅ Simulation Complete!")
            
            # Summary statistics
            st.subheader("📊 Final Results")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Samples", n_sim_samples)
            with col2:
                detected_anomalies = tp + fp
                st.metric("Detected Anomalies", detected_anomalies)
            with col3:
                actual_anomalies = tp + fn
                st.metric("Actual Anomalies", actual_anomalies)
            with col4:
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                st.metric("Precision", f"{precision:.2%}")
            
            # Performance metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                st.metric("Recall", f"{recall:.2%}")
            with col2:
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                st.metric("F1 Score", f"{f1:.2%}")
            with col3:
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                st.metric("False Positive Rate", f"{fpr:.2%}")
            with col4:
                fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
                st.metric("False Negative Rate", f"{fnr:.2%}")
            
            # Visualization tabs
            tab1, tab2, tab3, tab4 = st.tabs(["📈 Error Evolution", "🎯 Confusion Matrix", "📊 ROC Analysis", "📋 Detailed Results"])
            
            with tab1:
                fig, ax = plt.subplots(figsize=(12, 5))
                ax.plot(results['samples'], results['errors'], 'b-', alpha=0.7, label='Reconstruction Error', linewidth=2)
                ax.plot(results['samples'], results['thresholds'], 'r-', linewidth=2.5, label='Adaptive Threshold')
                
                # Shade anomalies
                for j in range(len(results['predictions'])):
                    if results['predictions'][j] == 1:
                        ax.axvspan(j-0.5, j+0.5, alpha=0.2, color='red')
                
                ax.set_xlabel('Sample Number', fontsize=12)
                ax.set_ylabel('Error/Threshold Value', fontsize=12)
                ax.set_title('Reconstruction Error Evolution with Adaptive Threshold', fontsize=14, fontweight='bold')
                ax.legend(loc='best', fontsize=11)
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
            
            with tab2:
                # Confusion matrix
                cm = np.array([[tn, fp], [fn, tp]])
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, ax=ax,
                           xticklabels=['Normal', 'Anomaly'],
                           yticklabels=['Normal', 'Anomaly'])
                ax.set_xlabel('Predicted', fontsize=12)
                ax.set_ylabel('Actual', fontsize=12)
                ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)
            
            with tab3:
                # ROC-like analysis
                thresholds_unique = sorted(set(results['thresholds']))
                tpr_list = []
                fpr_list = []
                
                for thresh in thresholds_unique:
                    preds = [1 if e > thresh else 0 for e in results['errors']]
                    tp_temp = sum((p == 1) and (a == 1) for p, a in zip(preds, results['actuals']))
                    fp_temp = sum((p == 1) and (a == 0) for p, a in zip(preds, results['actuals']))
                    fn_temp = sum((p == 0) and (a == 1) for p, a in zip(preds, results['actuals']))
                    tn_temp = sum((p == 0) and (a == 0) for p, a in zip(preds, results['actuals']))
                    
                    tpr = tp_temp / (tp_temp + fn_temp) if (tp_temp + fn_temp) > 0 else 0
                    fpr_val = fp_temp / (fp_temp + tn_temp) if (fp_temp + tn_temp) > 0 else 0
                    
                    tpr_list.append(tpr)
                    fpr_list.append(fpr_val)
                
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.plot(fpr_list, tpr_list, 'b-', linewidth=2, label='Threshold Curve')
                ax.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Classifier')
                ax.set_xlabel('False Positive Rate', fontsize=12)
                ax.set_ylabel('True Positive Rate', fontsize=12)
                ax.set_title('Threshold Performance Analysis', fontsize=14, fontweight='bold')
                ax.legend(fontsize=11)
                ax.grid(True, alpha=0.3)
                ax.set_xlim([0, 1])
                ax.set_ylim([0, 1])
                plt.tight_layout()
                st.pyplot(fig)
            
            with tab4:
                # Detailed results table
                df_results = pd.DataFrame({
                    'Sample': results['samples'],
                    'Error': [f"{e:.6f}" for e in results['errors']],
                    'Threshold': [f"{t:.6f}" for t in results['thresholds']],
                    'Predicted': ['Anomaly' if p == 1 else 'Normal' for p in results['predictions']],
                    'Actual': ['Anomaly' if a == 1 else 'Normal' for a in results['actuals']],
                    'Correct': ['✓' if p == a else '✗' for p, a in zip(results['predictions'], results['actuals'])]
                })
                st.dataframe(df_results, use_container_width=True)
                
                # Download option
                csv = df_results.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name="simulation_results.csv",
                    mime="text/csv"
                )

# ============================================================================
# Tab 3: Analytics
# ============================================================================

elif control_tab == "📊 Analytics":
    st.header("System Analytics")
    
    # Load prediction data if available
    predictions_file = Path("data/predictions.json")
    
    if predictions_file.exists():
        with open(predictions_file, 'r') as f:
            predictions = json.load(f)
        
        if predictions:
            # Create dataframe
            df = pd.DataFrame(predictions)
            
            # Summary statistics
            st.subheader("📈 Summary Statistics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Predictions", len(df))
            with col2:
                anomalies = df['is_anomaly'].sum()
                st.metric("Anomalies Detected", anomalies)
            with col3:
                avg_error = df['error'].mean()
                st.metric("Avg Error", f"{avg_error:.6f}")
            with col4:
                avg_threshold = df['threshold'].mean()
                st.metric("Avg Threshold", f"{avg_threshold:.6f}")
            
            # Visualizations
            tab1, tab2, tab3, tab4 = st.tabs(["Error Distribution", "Threshold Evolution", "Statistics", "Correlation"])
            
            with tab1:
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.hist(df['error'], bins=30, alpha=0.7, color='blue', edgecolor='black')
                ax.axvline(df['error'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["error"].mean():.4f}')
                ax.set_xlabel('Reconstruction Error', fontsize=12)
                ax.set_ylabel('Frequency', fontsize=12)
                ax.set_title('Error Distribution', fontsize=14, fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
            
            with tab2:
                fig, ax = plt.subplots(figsize=(12, 5))
                ax.plot(df.index, df['error'], 'b-', alpha=0.7, label='Error', linewidth=2)
                ax.plot(df.index, df['threshold'], 'r-', linewidth=2, label='Threshold')
                ax.set_xlabel('Sample', fontsize=12)
                ax.set_ylabel('Value', fontsize=12)
                ax.set_title('Threshold Adaptation Over Time', fontsize=14, fontweight='bold')
                ax.legend(fontsize=11)
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
            
            with tab3:
                st.subheader("Statistical Summary")
                stats_df = df[['error', 'threshold', 'mean_error', 'std_error']].describe()
                st.dataframe(stats_df, use_container_width=True)
            
            with tab4:
                fig, ax = plt.subplots(figsize=(8, 6))
                correlation = df[['error', 'threshold', 'mean_error', 'std_error']].corr()
                sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, ax=ax, square=True)
                ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)
        else:
            st.info("No prediction data available. Run a simulation first.")
    else:
        st.info("No prediction file found. Run a simulation to generate data.")

# ============================================================================
# Tab 4: Multi-Device Simulation
# ============================================================================

elif control_tab == "📈 Multi-Device":
    st.header("Multi-Device Monitoring")
    
    st.markdown("""
    Simulate multiple devices with different sensor characteristics,
    noise levels, and anomaly patterns.
    """)
    
    # Device configuration
    col1, col2 = st.columns(2)
    
    with col1:
        n_devices = st.slider("Number of Devices", 2, 5, 3)
        n_sim_samples_md = st.slider("Samples per Device", 50, 500, 100, step=10)
    
    with col2:
        anomaly_ratio_md = st.slider("Anomaly Ratio", 0.0, 0.3, 0.05, step=0.02)
        show_live = st.checkbox("Show Live Updates", value=True)
    
    if st.button("🚀 Start Multi-Device Simulation", use_container_width=True):
        # Create mock devices
        devices = {
            'DEV001': {'name': 'Vibration Sensor', 'type': 'Low Noise', 'sensitivity': 2.5},
            'DEV002': {'name': 'Temperature Sensor', 'type': 'Medium Noise', 'sensitivity': 3.0},
            'DEV003': {'name': 'Current Sensor', 'type': 'High Noise', 'sensitivity': 3.5},
            'DEV004': {'name': 'Pressure Sensor', 'type': 'Low Noise', 'sensitivity': 2.8},
            'DEV005': {'name': 'Acoustic Sensor', 'type': 'Medium Noise', 'sensitivity': 3.2},
        }
        
        selected_devices = {k: v for k, v in list(devices.items())[:n_devices]}
        
        # Create results storage
        device_results = {did: {
            'errors': [],
            'thresholds': [],
            'anomalies': []
        } for did in selected_devices.keys()}
        
        # Simulation containers
        progress_container = st.container()
        results_container = st.container()
        
        with progress_container:
            progress_bar = st.progress(0)
            status_text = st.empty()
        
        # Simulate each device
        total_iterations = len(selected_devices) * n_sim_samples_md
        iteration = 0
        
        for device_id, device_info in selected_devices.items():
            simulator = SensorDataSimulator(seed=hash(device_id) % 1000)
            threshold = AdaptiveThreshold(
                window_size=50,
                sensitivity_k=device_info['sensitivity'],
                ema_alpha=0.3
            )
            
            # Generate data
            X_test, y_test = simulator.generate_dataset(
                n_samples=n_sim_samples_md,
                anomaly_ratio=anomaly_ratio_md
            )
            
            for i in range(n_sim_samples_md):
                # Simulate error
                error = np.random.exponential(scale=0.1) + np.random.normal(0, 0.02)
                if y_test[i] == 1:
                    error *= 3  # Amplify anomalies
                
                # Get threshold status
                is_anomaly = threshold.detect(error)
                
                # Store results
                device_results[device_id]['errors'].append(error)
                device_results[device_id]['thresholds'].append(threshold.current_threshold)
                device_results[device_id]['anomalies'].append(1 if is_anomaly else 0)
                
                # Update progress
                iteration += 1
                progress = iteration / total_iterations
                progress_bar.progress(progress)
                status_text.text(f"Simulating {device_id}... Sample {i+1}/{n_sim_samples_md}")
        
        # Display results
        st.success("✅ Multi-Device Simulation Complete!")
        
        with results_container:
            # Device cards
            st.subheader("📊 Per-Device Performance")
            
            cols = st.columns(n_devices)
            
            for idx, (device_id, device_info) in enumerate(selected_devices.items()):
                with cols[idx]:
                    errors = device_results[device_id]['errors']
                    anomalies = device_results[device_id]['anomalies']
                    
                    st.markdown(f"### {device_info['name']}")
                    st.markdown(f"**ID:** {device_id}")
                    st.markdown(f"**Type:** {device_info['type']}")
                    st.metric("Anomalies Detected", sum(anomalies))
                    st.metric("Avg Error", f"{np.mean(errors):.4f}")
                    st.metric("Max Error", f"{np.max(errors):.4f}")
            
            # Comparative charts
            st.subheader("📈 Comparative Analysis")
            
            tab1, tab2 = st.tabs(["Error Comparison", "Performance Comparison"])
            
            with tab1:
                fig, axes = plt.subplots(n_devices, 1, figsize=(12, 3*n_devices))
                if n_devices == 1:
                    axes = [axes]
                
                for idx, (device_id, device_info) in enumerate(selected_devices.items()):
                    ax = axes[idx]
                    errors = device_results[device_id]['errors']
                    thresholds = device_results[device_id]['thresholds']
                    
                    ax.plot(errors, 'b-', alpha=0.7, label='Error')
                    ax.plot(thresholds, 'r-', linewidth=2, label='Threshold')
                    ax.set_title(f"{device_info['name']} ({device_id})")
                    ax.set_ylabel('Value')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                
                axes[-1].set_xlabel('Sample')
                plt.tight_layout()
                st.pyplot(fig)
            
            with tab2:
                performance_data = []
                for device_id, device_info in selected_devices.items():
                    anomalies = device_results[device_id]['anomalies']
                    errors = device_results[device_id]['errors']
                    
                    performance_data.append({
                        'Device': device_info['name'],
                        'Anomalies': sum(anomalies),
                        'Avg Error': np.mean(errors),
                        'Max Error': np.max(errors),
                        'Detection Rate': sum(anomalies) / len(anomalies) if len(anomalies) > 0 else 0
                    })
                
                perf_df = pd.DataFrame(performance_data)
                
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                
                # Bar chart - anomalies
                axes[0].bar(perf_df['Device'], perf_df['Anomalies'], color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#4CAF50'][:n_devices])
                axes[0].set_title('Anomalies Detected per Device')
                axes[0].set_ylabel('Count')
                axes[0].tick_params(axis='x', rotation=45)
                axes[0].grid(True, alpha=0.3, axis='y')
                
                # Line chart - detection rate
                axes[1].plot(perf_df['Device'], perf_df['Detection Rate'], marker='o', linewidth=2, markersize=8)
                axes[1].set_title('Detection Rate per Device')
                axes[1].set_ylabel('Rate')
                axes[1].set_ylim([0, max(perf_df['Detection Rate']) * 1.2])
                axes[1].tick_params(axis='x', rotation=45)
                axes[1].grid(True, alpha=0.3)
                
                plt.tight_layout()
                st.pyplot(fig)

# ============================================================================
# Footer
# ============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p><strong>Self-Adaptive Edge-Based Fault Prediction System</strong></p>
    <p>Real-time anomaly detection with TinyML and dynamic thresholding</p>
    <p>© 2026 - Patent-level Innovation</p>
</div>
""", unsafe_allow_html=True)
