# 🦠 AI-Based Disease Outbreak Early Warning System

A fully interactive data dashboard built with **Python + Streamlit** that analyzes global disease outbreak data to detect trends, identify high-risk regions, and provide early warning signals.

---

## 📋 Project Overview

This system ingests a CSV dataset containing weekly disease case reports across 10 countries and 5 diseases (COVID-19, Influenza, Dengue, Cholera, Ebola, Mpox). It then:

- **Detects high-risk regions** based on case volume and fatality rates
- **Identifies the fastest-growing outbreak areas**
- **Visualizes disease trends** with interactive charts
- **Forecasts future case counts** using linear trend analysis
- **Exports filtered reports** as downloadable CSV files

---

## 📁 Project Structure

```
disease_outbreak_system/
│
├── app.py              ← Main Streamlit dashboard application
├── dataset.csv         ← Realistic global outbreak dataset (2023)
├── requirements.txt    ← Python dependencies
└── README.md           ← You are here
```

---

## 🚀 How to Run

### Step 1 — Prerequisites
Make sure you have **Python 3.9+** installed.
Check with: `python --version`

### Step 2 — Install Dependencies
Open your terminal, navigate to the project folder, and run:

```bash
pip install -r requirements.txt
```

This installs: `streamlit`, `pandas`, `numpy`, `matplotlib`, `seaborn`.

### Step 3 — Launch the App
```bash
streamlit run app.py
```

Your browser will automatically open at `http://localhost:8501`.

---

## 🎛️ How to Use the Dashboard

### Sidebar Filters
| Filter | Description |
|--------|-------------|
| **Country / Region** | Select one or more of the 10 tracked countries |
| **Disease** | Filter by disease type (COVID-19, Influenza, etc.) |
| **Date Range** | Pick a custom start and end date |
| **Prediction** | Choose a country + disease pair for forecasting |

### Dashboard Sections

1. **Key Metrics** — Total Cases, Deaths, Recovered, Active Cases + CFR
2. **Early Warning Alerts** — Highest-risk region, fastest-growing area, disease-level risk badges
3. **Cases Over Time** — Line chart with per-disease breakdown
4. **Cases by Region** — Horizontal bar chart, high-risk country highlighted in red
5. **Case-Fatality Rate** — Grouped bar chart by country and disease
6. **Risk Intensity Heatmap** — Monthly case volume matrix per country
7. **Trend Prediction** — 4-week forecast using linear regression
8. **Data Table** — Filterable record view
9. **Download Button** — Export current filtered view as CSV

---

## 📊 Dataset Description

**File:** `dataset.csv`  
**Rows:** ~520 weekly records  
**Period:** January 2023 — December 2023  

| Column | Type | Description |
|--------|------|-------------|
| `Date` | Date | Week start date (YYYY-MM-DD) |
| `Country` | String | Country/Region name |
| `Disease` | String | Disease name |
| `Cases` | Integer | Reported cases that week |
| `Deaths` | Integer | Reported deaths that week |
| `Recovered` | Integer | Reported recoveries that week |

**Countries covered:** USA, India, Brazil, Germany, Nigeria, China, UK, France, South Africa, Indonesia  
**Diseases covered:** COVID-19, Influenza, Dengue, Cholera, Ebola, Mpox

---

## 🧠 Technical Architecture

```
dataset.csv
    ↓
load_data()          — Pandas CSV loader (cached with @st.cache_data)
    ↓
preprocess_data()    — Date parsing, null handling, derived columns
    ↓
filter_data()        — Sidebar filter application
    ↓
Visualisation layer  — Matplotlib + Seaborn charts
    ↓
Streamlit UI         — Interactive dashboard with HTML/CSS customization
```

### Derived Columns (auto-computed)
- `Active` = Cases − Deaths − Recovered
- `CFR (%)` = Deaths / Cases × 100
- `Recovery Rate (%)` = Recovered / Cases × 100
- `Month` = Year-Month period string

### Risk Classification Logic
| Level | Criteria |
|-------|----------|
| 🔴 CRITICAL | CFR ≥ 15% OR case share ≥ 20% of total |
| 🟠 HIGH | CFR ≥ 5% OR case share ≥ 10% |
| 🟡 MODERATE | CFR ≥ 2% OR case share ≥ 5% |
| 🟢 LOW | Below all above thresholds |

### Prediction Model
Uses **numpy.polyfit** (degree-1 polynomial = linear regression) on historical case data. Projects the trend 4 weeks beyond the last data point. This is a simplified forecasting approach — production systems would use ARIMA, Prophet, or neural models.

---

## 🔧 Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| App won't open | Make sure port 8501 is free, or run `streamlit run app.py --server.port 8502` |
| Blank charts | Ensure `dataset.csv` is in the same folder as `app.py` |
| Slow loading | First run may be slow; Streamlit caches data after that |

---

## 📝 Notes

- All data is **simulated/illustrative** and intended for educational and demonstration purposes only.
- The prediction model is a simplified linear regression — not suitable for real public health decisions.
- For production use, replace `dataset.csv` with a real data feed (WHO, CDC, ECDC APIs).

---

## 🌐 Potential Extensions

- Connect to live WHO/CDC data APIs
- Add ARIMA/Prophet forecasting
- Email/SMS alerting for threshold breaches
- Multi-year trend comparison
- Per-capita normalization by population

---

*Built with Python · Streamlit · Pandas · NumPy · Matplotlib · Seaborn*
