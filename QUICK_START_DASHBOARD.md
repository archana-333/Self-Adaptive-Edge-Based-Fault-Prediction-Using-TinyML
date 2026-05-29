# Dashboard Quick Start

## One-Minute Setup

### 1. Install (if not already done)
```bash
pip install streamlit plotly
```

### 2. Run
```bash
streamlit run dashboard.py
```

### 3. Open
Browser opens automatically to: `http://localhost:8501`

---

## Three-Minute Demo

1. **Train Tab:**
   - Use default values
   - Click "Train System"
   - Wait 2-3 minutes

2. **Simulation Tab:**
   - Use default values
   - Click "Start Simulation"
   - Watch real-time visualization

3. **Results:**
   - View confusion matrix
   - Download CSV
   - Show performance metrics

---

## Dashboard Tabs

| Tab | Purpose | Time |
|-----|---------|------|
| 🏋️ Train | Train autoencoder model | 2-3 min |
| 🎯 Simulate | Real-time anomaly detection | 1-2 min |
| 📊 Analytics | View saved results | Instant |
| 📈 Multi-Device | Compare 2-5 devices | 3-5 min |

---

## Key Features

✅ Interactive hyperparameter tuning  
✅ Real-time error/threshold visualization  
✅ Confusion matrix display  
✅ Performance metrics (precision, recall, F1)  
✅ Multi-device simulation  
✅ CSV export  
✅ Correlation analysis  

---

## For Panel Presentation

1. **Pre-run:** Train system and save state
2. **Live demo:** Show simulation tab
3. **Switch to:** Multi-device for scalability
4. **Download:** CSV results as proof
5. **Total time:** ~15 minutes demo

---

## Troubleshooting

```bash
# Port already in use?
streamlit run dashboard.py --server.port 8502

# Cache issues?
streamlit cache clear

# Need to reinstall?
pip install --upgrade streamlit plotly
```

---

**Dashboard ready for presentations!** 🎉