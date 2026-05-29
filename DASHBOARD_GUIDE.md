# Dashboard Guide - Interactive Simulation Visualization

## Overview

The dashboard provides a **web-based interactive interface** for visualizing and controlling the fault prediction system in real-time.

Features:
- ✅ Train the system with configurable parameters
- ✅ Run live simulations with real-time visualization
- ✅ View detailed analytics and statistics
- ✅ Multi-device monitoring and comparison
- ✅ Export results as CSV

---

## Installation

### 1. Install Dashboard Dependencies

```bash
pip install streamlit plotly
```

Or install from the updated requirements:

```bash
pip install -r requirements.txt
```

### 2. Verify Installation

```bash
streamlit --version
python -c "import plotly; print('Plotly OK')"
```

---

## Running the Dashboard

### Quick Start

```bash
cd "d:\NITR Stuffs\Self-Adaptive Edge-Based Fault Prediction System Using TinyML"
streamlit run dashboard.py
```

This will open the dashboard in your default browser at `http://localhost:8501`

### Command Line Options

```bash
# Run with custom port
streamlit run dashboard.py --server.port 8502

# Run in headless mode (no browser)
streamlit run dashboard.py --logger.level=debug

# Run with custom configuration
streamlit run dashboard.py --client.toolbarPosition=bottom
```

---

## Dashboard Features

### Tab 1: 🏋️ Train System

**Purpose:** Train the autoencoder model from scratch

**Controls:**
- **Training Samples:** Number of synthetic data points (500-3000)
- **Training Epochs:** Neural network epochs (10-100)
- **Encoding Dimension:** Autoencoder bottleneck size (1-16)
- **Sensitivity (k):** Threshold sensitivity constant (1.0-5.0)

**Actions:**
1. Adjust parameters using sliders
2. Click "🚀 Train System" button
3. Watch progress with visual feedback
4. See training statistics on completion

**Output:**
- System status: ✅ Ready
- Display training parameters
- Enable simulation tab

---

### Tab 2: 🎯 Run Simulation

**Purpose:** Run real-time anomaly detection with visualization

**Controls:**
- **Simulation Samples:** Number of test samples (10-500)
- **Anomaly Ratio:** Percentage of injected anomalies (0-50%)
- **Speed:** Simulation speed (Slow/Normal/Fast)

**Live Displays:**
1. Progress bar with sample count
2. Real-time metrics:
   - True Positives
   - False Positives
   - True Negatives
   - False Negatives
   - Accuracy

3. Real-time error plot:
   - Blue line: Reconstruction error
   - Red line: Adaptive threshold
   - Red shaded areas: Detected anomalies

**Results Tabs:**
- **📈 Error Evolution:** Full error vs threshold plot
- **🎯 Confusion Matrix:** Classification breakdown
- **📊 ROC Analysis:** Threshold performance curve
- **📋 Detailed Results:** Per-sample breakdown with download

---

### Tab 3: 📊 Analytics

**Purpose:** Analyze saved prediction data

**Features:**
1. **Summary Statistics:**
   - Total predictions
   - Anomalies detected
   - Average error
   - Average threshold

2. **Error Distribution:**
   - Histogram of reconstruction errors
   - Mean line overlay
   - Statistical summary

3. **Threshold Evolution:**
   - Time-series plot of error and threshold
   - Shows adaptation over time
   - Identifies anomaly regions

4. **Statistical Summary:**
   - Mean, std, min, max for key metrics
   - Percentile analysis

5. **Correlation Matrix:**
   - Feature relationships
   - Heatmap visualization

---

### Tab 4: 📈 Multi-Device

**Purpose:** Simulate multiple sensors with different characteristics

**Controls:**
- **Number of Devices:** 2-5 simultaneous devices
- **Samples per Device:** 50-500 samples each
- **Anomaly Ratio:** 0-30% anomalies
- **Live Updates:** Toggle real-time feedback

**Simulated Devices:**
1. **DEV001 - Vibration Sensor:** Low noise, high sensitivity
2. **DEV002 - Temperature Sensor:** Medium noise, standard sensitivity
3. **DEV003 - Current Sensor:** High noise, low sensitivity
4. **DEV004 - Pressure Sensor:** Low noise, medium sensitivity
5. **DEV005 - Acoustic Sensor:** Medium noise, standard sensitivity

**Results Display:**
- Per-device performance cards
- Anomalies detected per device
- Average error statistics
- Error evolution plots
- Comparative performance charts

---

## Usage Examples

### Example 1: Quick Demo

```
1. Open dashboard: streamlit run dashboard.py
2. Go to "Train System" tab
3. Use default parameters
4. Click "Train System" (2-3 minutes)
5. Go to "Run Simulation" tab
6. Click "Start Simulation" (1-2 minutes)
7. View results in tabs
```

**Time:** ~5 minutes total

### Example 2: Multi-Device Comparison

```
1. Train system as above
2. Go to "Multi-Device" tab
3. Set "Number of Devices" to 5
4. Set "Samples per Device" to 100
5. Set "Anomaly Ratio" to 10%
6. Click "Start Multi-Device Simulation"
7. Analyze per-device performance
8. Compare detection rates
```

**Time:** ~3-5 minutes

### Example 3: Parameter Tuning

```
1. Train with different sensitivity values (1.0, 3.0, 5.0)
2. Run simulation for each
3. Compare results in Analytics tab
4. Note which sensitivity works best
5. Retrain with optimal sensitivity
```

**Time:** ~10-15 minutes

---

## Performance Tips

### For Faster Simulation
1. Reduce "Simulation Samples" (use 50 instead of 100)
2. Select "Fast" speed
3. Use "Normal" anomaly ratio (5-10%)

### For Better Visualization
1. Use "Slow" speed for detailed observation
2. Increase samples for more data points
3. Run analytics after multiple simulations

### For Debugging
1. Open browser developer console (F12)
2. Check browser console for errors
3. Check terminal output for Python errors

---

## Troubleshooting

### Dashboard Won't Start
```bash
# Check if port 8501 is in use
lsof -i :8501

# Use different port
streamlit run dashboard.py --server.port 8502
```

### Module Not Found Error
```bash
# Reinstall dependencies
pip install --upgrade streamlit plotly tensorflow

# Verify imports
python -c "import streamlit; import plotly; import tensorflow"
```

### Slow Performance
```bash
# Use lighter parameters
# - Reduce training epochs to 20
# - Reduce simulation samples to 50
# - Use "Fast" simulation speed
```

### Charts Not Displaying
```bash
# Clear cache
streamlit cache clear

# Restart dashboard
streamlit run dashboard.py
```

---

## Keyboard Shortcuts (in Browser)

- `C` - Clear cache
- `R` - Rerun script
- `S` - Show settings
- `Q` - Quit

---

## Exporting Results

### CSV Export
1. Run simulation
2. Go to "Detailed Results" tab
3. Click "📥 Download Results as CSV"
4. File saved as `simulation_results.csv`

### Screenshot
1. Use browser screenshot tools
2. Or press `Print Screen` and paste

### PDF Report
1. Use browser "Print to PDF"
2. Select relevant tabs
3. Customize layout

---

## Advanced Configuration

### Streamlit Config File

Create `.streamlit/config.toml`:

```toml
[client]
showErrorDetails = true

[logger]
level = "debug"

[theme]
primaryColor = "#2E86AB"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"
```

### Custom Port Configuration

```bash
streamlit run dashboard.py --server.port 8080 --server.headless true
```

---

## Integration with Panel Presentation

The dashboard is perfect for live demonstrations during panel presentations:

1. **Pre-load trained model** before presentation
2. **Run simulation** to show real-time detection
3. **Switch to Multi-Device** for scalability demo
4. **Show Analytics** for performance proof

---

## Architecture

```
dashboard.py
├── Session State Management (cached system, history)
├── Sidebar Controls
│   ├── Tab Selection
│   └── Parameter Controls
├── Main Content
│   ├── Train System
│   ├── Run Simulation
│   ├── Analytics
│   └── Multi-Device
└── Footer
```

---

## Next Steps

1. **Install dependencies:** `pip install -r requirements.txt`
2. **Run dashboard:** `streamlit run dashboard.py`
3. **Train system:** Use Train System tab
4. **Run simulation:** Use Run Simulation tab
5. **Analyze results:** Use Analytics & Multi-Device tabs
6. **Export data:** Download CSV files

---

**Dashboard is ready for panel presentations!** 🎉