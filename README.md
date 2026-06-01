# 🧠 Hyperliquid Trader Intelligence Dashboard

An advanced, production-grade Streamlit + Plotly dashboard that analyses the relationship between **Hyperliquid trader performance** and the **Bitcoin Fear/Greed Index** — with statistical analysis, risk profiling, K-means trader clustering, and full export capabilities.

---

## ✨ Dashboard Tabs

| Tab | What it shows |
|---|---|
| **📋 Overview** | 9 KPIs (PnL · Win Rate · Sharpe · Drawdown · Profit Factor), 3-panel timeline chart |
| **🪙 Asset Analysis** | Treemap, PnL bar (angle-fixed), win-rate bar, asset × sentiment heatmap, bubble chart |
| **😨 Sentiment Impact** | Violin + box plots, sentiment transition analysis, faceted asset bars |
| **🏆 Trader Leaderboard** | Full risk profile (Sharpe, drawdown, profit factor), K-means clustering scatter |
| **⏱️ Time Intelligence** | Rolling 7/30d MA, day-of-week × sentiment heatmap, monthly PnL heatmap |
| **↕️ Long vs Short** | Side-by-side performance split by sentiment class |
| **🔬 Statistical Dive** | Pearson correlation matrix, PnL distribution + boxen, linear regression with R²/p-value |
| **⚖️ Leverage & Risk** | Leverage distribution (violin marginal), bucket PnL, win-rate by bucket |

---

## 📦 Datasets

| File | Key columns |
|---|---|
| **Hyperliquid Historical Data** | `account`, `symbol`, `time` (ms Unix), `closedPnl`, `size`, `leverage`, `side` |
| **Bitcoin Fear/Greed Index** | `Date`, `Classification` |

> **Note:** Raw API spot ID `@107` is automatically remapped to `HYPE` before any aggregation.

---

## 🚀 Quick Start

### 1. Clone / download

```bash
git clone <your-repo-url>
cd hyperliquid-dashboard
```

### 2. Create a virtual environment

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run

```bash
streamlit run app.py
```

Opens at **http://localhost:8501**. Upload both CSVs via the sidebar.

---

## 🗂️ Project Structure

```
hyperliquid-dashboard/
├── app.py                   # Main Streamlit app (8 tabs)
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml          # Dark theme + server settings
└── utils/
    ├── __init__.py
    ├── data_loader.py        # Ingest, normalise, merge pipeline
    └── analytics.py         # All analytics (KPIs, rolling, clustering, stats)
```

---

## 🔑 Key Engineering Decisions

| Decision | Detail |
|---|---|
| **Symbol normalisation** | `@107` → `HYPE` in `data_loader.py` before any `groupby`, so HYPE PnL consolidates |
| **Win rate formula** | Aggregate raw fills into `(account, symbol, Date)` windows first; wins = windows where `closedPnl > 0` |
| **Number formatting** | `f"{value:,}"` Western comma grouping throughout (e.g. `211,224`) |
| **No DOM overlap** | All KPI cards use isolated `st.columns()` + `st.container()` blocks |
| **X-axis rotation** | All token-name X-axes use `tickangle=-45` with `automargin=True` |
| **Y-axis SI prefix** | `tickformat="$,.3s"` → `$1.0M`, `$500K` |
| **K-means clustering** | Pure NumPy implementation — no sklearn required |
| **Stats** | `scipy.stats.linregress` for regression; Pearson via `pandas.DataFrame.corr` |

---

## ☁️ Deploy to Streamlit Community Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app
3. Select repo, branch `main`, file `app.py`
4. Click **Deploy** — no secrets needed
