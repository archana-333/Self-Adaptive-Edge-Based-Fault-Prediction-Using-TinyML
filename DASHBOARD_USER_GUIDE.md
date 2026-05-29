# Interactive UI Dashboard - User Guide

## 🎯 What You Get

A professional **web-based interactive dashboard** built with Streamlit for visualizing and controlling your fault prediction system.

---

## 📋 Dashboard Overview

### Four Main Tabs

#### 1. 🏋️ **Train System Tab**
Interactive model training with real-time progress

**Features:**
- Slider controls for all hyperparameters
- Real-time training progress bar
- Live status updates
- Automatic validation

**Parameters You Can Adjust:**
- Training Samples (500-3000)
- Epochs (10-100)
- Encoding Dimension (1-16)
- Sensitivity Factor (1.0-5.0)

**Output:**
- Training completion confirmation
- Parameter summary display
- System ready status

---

#### 2. 🎯 **Run Simulation Tab**
Real-time anomaly detection visualization

**Features:**
- Live error vs threshold plotting
- Real-time confusion matrix
- Performance metrics updating per sample
- Anomaly highlighting

**Controls:**
- Number of samples (10-500)
- Anomaly ratio (0-50%)
- Simulation speed (Slow/Normal/Fast)

**Visualizations:**
1. **Real-time plots:**
   - Blue line: Reconstruction error
   - Red line: Adaptive threshold
   - Red regions: Detected anomalies

2. **Live metrics:**
   - True Positives / False Positives
   - True Negatives / False Negatives
   - Accuracy percentage

3. **Result analysis tabs:**
   - Error evolution plot
   - Confusion matrix heatmap
   - ROC analysis curve
   - Detailed results table with CSV export

---

#### 3. 📊 **Analytics Tab**
Post-simulation data analysis

**Shows:**
- Error distribution histogram
- Threshold adaptation timeline
- Statistical summary table
- Correlation matrix

**Data Available:**
- Mean, std dev, min, max of errors
- Threshold evolution
- Sample-by-sample breakdown
- Feature correlations

---

#### 4. 📈 **Multi-Device Tab**
Simulate multiple sensors simultaneously

**Simulated Devices:**
- DEV001: Vibration Sensor (low noise)
- DEV002: Temperature Sensor (medium noise)
- DEV003: Current Sensor (high noise)
- DEV004: Pressure Sensor (low noise)
- DEV005: Acoustic Sensor (medium noise)

**Analysis:**
- Per-device performance cards
- Anomalies detected per device
- Error evolution per device
- Comparative performance charts
- Detection rate comparison

---

## 🚀 How to Run

### Step 1: Install Dependencies

```bash
# Navigate to project directory
cd "d:\NITR Stuffs\Self-Adaptive Edge-Based Fault Prediction System Using TinyML"

# Install Streamlit and Plotly
pip install streamlit plotly

# Or use requirements file (if space available)
pip install -r requirements.txt
```

### Step 2: Start the Dashboard

```bash
streamlit run dashboard.py
```

**Expected Output:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

### Step 3: Open in Browser

- Automatically opens in default browser
- Or manually go to: `http://localhost:8501`

---

## 📊 Using the Dashboard

### Quick Start Workflow

1. **Train the System** (2-3 minutes)
   - Go to "Train System" tab
   - Keep default values or adjust as needed
   - Click "Train System"
   - Wait for completion

2. **Run a Simulation** (1-2 minutes)
   - Go to "Run Simulation" tab
   - Adjust sample count and anomaly ratio
   - Click "Start Simulation"
   - Watch real-time visualization

3. **View Results** (1 minute)
   - Click through result tabs
   - View metrics and charts
   - Download CSV if needed

4. **Try Multi-Device** (3-5 minutes)
   - Go to "Multi-Device" tab
   - Select number of devices
   - Run simulation
   - Compare device performance

---

## 🎨 Dashboard Features Explained

### Real-Time Visualization

**Error Plot:**
- X-axis: Sample number
- Y-axis: Error value
- Blue line shows actual reconstruction error
- Red line shows the adaptive threshold
- They converge over time as system learns

**Anomaly Indicators:**
- Red shaded regions = anomalies detected
- System marks these in real-time
- You see immediate response to anomalies

### Metrics Display

**Confusion Matrix Terms:**
- **TP (True Positive):** Correctly detected anomaly
- **FP (False Positive):** Incorrectly flagged as anomaly
- **TN (True Negative):** Correctly identified as normal
- **FN (False Negative):** Missed anomaly

### Result Tabs

**Error Evolution:**
- Shows complete error history
- Threshold adaptation visible
- Anomaly regions highlighted

**Confusion Matrix:**
- Heatmap visualization
- Color intensity shows frequency
- Diagonal = correct predictions

**ROC Analysis:**
- Performance curve as threshold changes
- Closer to top-left = better
- Shows trade-offs between TP and FP

**Detailed Results:**
- Per-sample breakdown
- Error, threshold, and prediction
- CSV download for external analysis

---

## 💡 Example Scenarios

### Scenario 1: Sensitivity Testing

```
1. Train with default settings
2. Run simulation at 5% anomaly rate
   → Record precision/recall
3. Retrain with sensitivity k=2.0
4. Run same simulation
   → Compare results
5. Retrain with sensitivity k=4.0
6. Run same simulation
   → Find optimal sensitivity
```

### Scenario 2: Noise Comparison

```
1. Train system
2. Run multi-device simulation
3. Compare performance:
   - DEV001 (low noise): High accuracy
   - DEV002 (medium noise): Medium accuracy
   - DEV003 (high noise): Lower accuracy
4. See device-specific adaptation in action
```

### Scenario 3: Scalability Demo

```
1. Train system
2. Run simulation with 100 samples, 5% anomalies
3. Export results
4. Run simulation with 500 samples, 10% anomalies
5. Export results
6. Compare performance across scales
```

---

## 📈 Understanding the Charts

### Error Distribution

```
Shows how many times each error value appears
- Normal mode: Peak at low values
- With anomalies: Tail extends to high values
- Mean line: Average error
```

### Threshold Evolution

```
Red line = Adaptive threshold over time
- Starts high (conservative)
- Gradually decreases (learns normal behavior)
- Plateaus when stable
- Spikes briefly during anomalies
```

### Correlation Matrix

```
Shows relationships between variables:
- Green (1.0) = Perfect correlation
- White (0) = No correlation
- Red (-1.0) = Negative correlation
```

---

## 🎯 For Panel Presentation

The dashboard is perfect for demonstrating your system:

### Pre-Presentation Checklist
- [ ] Train system beforehand (save model)
- [ ] Pre-load results for instant display
- [ ] Test all tabs work smoothly
- [ ] Check internet connection for fonts/icons
- [ ] Have backup screenshots ready

### During Presentation
1. **Start dashboard** before panel arrives
2. **Show Train tab** → Explain hyperparameters
3. **Run live simulation** → Highlight real-time adaptation
4. **Switch to Multi-Device** → Show scalability
5. **Show Analytics** → Prove accuracy claims
6. **Download CSV** → Show research reproducibility

### Live Demo Tips
- Use "Fast" speed for quicker demos
- Start with 10% anomaly ratio (easy to see)
- Use 100 samples (short but meaningful)
- Have talking points for each visualization
- Be ready to explain the math

---

## 🔧 Customization

### Change Dashboard Colors

Edit the CSS in `dashboard.py`:
```python
# Blue theme (default)
primaryColor = "#2E86AB"

# Green theme
primaryColor = "#4CAF50"

# Orange theme
primaryColor = "#F18F01"
```

### Add Custom Metrics

Add new metrics in the simulation loop:
```python
# Example: Add energy consumption metric
metric_displays['energy'].metric("Energy", f"{value:.2f} mW")
```

### Change Device List

Edit the device definitions:
```python
devices = {
    'DEV001': {'name': 'Your Device', 'type': 'Type', 'sensitivity': 2.5},
}
```

---

## 🐛 Troubleshooting

### Issue: Dashboard Won't Start
**Solution:**
```bash
# Clear Streamlit cache
streamlit cache clear

# Try different port
streamlit run dashboard.py --server.port 8502
```

### Issue: Slow Performance
**Solution:**
- Reduce samples (use 50 instead of 100)
- Use "Fast" simulation speed
- Close other applications

### Issue: Charts Not Displaying
**Solution:**
- Refresh browser (F5)
- Clear browser cache (Ctrl+Shift+Delete)
- Try different browser (Chrome/Firefox)

### Issue: Import Error
**Solution:**
```bash
# Reinstall dependencies
pip install --upgrade streamlit plotly tensorflow

# Verify installation
python -c "import streamlit; print('OK')"
```

---

## 📚 Dashboard Architecture

```
dashboard.py
│
├── Session State
│   ├── system_trained (bool)
│   ├── system (object)
│   └── simulation_history (list)
│
├── Sidebar
│   └── Control Selection (4 tabs)
│
├── Tab 1: Train System
│   ├── Parameter sliders
│   ├── Progress tracking
│   └── Status display
│
├── Tab 2: Run Simulation
│   ├── Configuration controls
│   ├── Real-time metrics
│   ├── Live plots
│   └── Result tabs
│
├── Tab 3: Analytics
│   ├── Summary statistics
│   ├── Visualizations
│   └── Data export
│
└── Tab 4: Multi-Device
    ├── Device configuration
    ├── Parallel simulation
    └── Comparative analysis
```

---

## 🎓 Learning Resources

### Understanding the System
- Read `README.md` for overview
- Study `src/adaptive_threshold.py` for algorithms
- Check `src/train_autoencoder.py` for model details

### Dashboard Code
- Explore `dashboard.py` structure
- Modify components easily
- Add your own visualizations

### Presentation
- Use `PROJECT_PRESENTATION.md` for content
- Import dashboard charts into PowerPoint
- Combine with live demo for impact

---

## ✅ Checklist: Dashboard Ready

- [ ] Dependencies installed (streamlit, plotly)
- [ ] dashboard.py file in place
- [ ] Tested "Train System" tab
- [ ] Tested "Run Simulation" tab
- [ ] Verified "Analytics" loads data
- [ ] Confirmed "Multi-Device" works
- [ ] Created backup screenshots
- [ ] Ready for presentation

---

## 🚀 Next Steps

1. **Install:** `pip install streamlit plotly`
2. **Run:** `streamlit run dashboard.py`
3. **Train:** Use Train System tab
4. **Simulate:** Use Run Simulation tab
5. **Present:** Use for panel demonstration

**Your interactive UI is ready!** 🎉