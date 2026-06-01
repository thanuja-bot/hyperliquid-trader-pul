"""
Hyperliquid Trader Performance & Bitcoin Sentiment Dashboard
Advanced production-grade Streamlit + Plotly application.

Tabs:
  1. Overview          — KPIs, cumulative PnL, sentiment distribution
  2. Asset Analysis    — PnL treemap, bar chart, win rate, heatmap
  3. Sentiment Impact  — Violin plots, sentiment transition, daily overlay
  4. Trader Leaderboard— Sharpe, drawdown, profit factor, clustering scatter
  5. Time Intelligence — Rolling metrics, day-of-week heatmap, monthly heatmap
  6. Long vs Short     — Side performance split by sentiment
  7. Statistical Dive  — Correlation matrix, PnL distribution, regression
  8. Leverage & Risk   — Distribution, bucket PnL, scatter
"""

import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.data_loader import load_trader_data, load_sentiment_data, merge_datasets
from utils.analytics import (
    compute_kpis,
    compute_asset_pnl,
    compute_win_rate_by_asset,
    compute_sentiment_pnl,
    compute_trader_leaderboard,
    compute_daily_pnl,
    compute_sentiment_win_rate,
    compute_leverage_analysis,
    compute_top_traders_by_sentiment,
    compute_rolling_metrics,
    compute_long_short_split,
    compute_long_short_summary,
    compute_asset_sentiment_heatmap,
    compute_correlation_matrix,
    compute_day_of_week_heatmap,
    compute_pnl_distribution,
    compute_trader_clusters,
    compute_sentiment_transition_impact,
    compute_monthly_heatmap,
)

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hyperliquid Intelligence Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Colour constants ──────────────────────────────────────────────────────────
SENT_COLORS = {
    "Extreme Fear": "#d62728",
    "Fear":         "#ff7f0e",
    "Neutral":      "#aec7e8",
    "Greed":        "#2ca02c",
    "Extreme Greed":"#1f77b4",
    "Unknown":      "#7f7f7f",
}
SENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 Hyperliquid Intelligence")
    st.markdown("**Upload datasets to begin**")

    trader_file    = st.file_uploader("📊 Hyperliquid Trader Data (CSV)",  type=["csv"], key="trader")
    sentiment_file = st.file_uploader("😨 Bitcoin Fear/Greed Index (CSV)", type=["csv"], key="sentiment")

    st.markdown("---")
    with st.expander("ℹ️ Expected columns"):
        st.markdown(
            "**Trader CSV:** `account`, `symbol`, `time` (ms), `closedPnl`, "
            "`size`, `leverage`, `side`\n\n"
            "**Sentiment CSV:** `Date`, `Classification`"
        )

# ── Load & cache data ─────────────────────────────────────────────────────────
@st.cache_data(show_spinner="⚙️ Processing data pipeline…")
def get_data(t_bytes: bytes, s_bytes: bytes):
    trader    = load_trader_data(t_bytes)
    sentiment = load_sentiment_data(s_bytes)
    merged    = merge_datasets(trader, sentiment)
    return trader, sentiment, merged


if trader_file and sentiment_file:
    trader_raw, sentiment_raw, df = get_data(
        trader_file.getvalue(), sentiment_file.getvalue()
    )
else:
    st.title("🧠 Hyperliquid Trader Intelligence Dashboard")
    c1, c2, c3 = st.columns(3)
    c1.info("📤 Upload **Trader Data** CSV")
    c2.info("📤 Upload **Fear/Greed** CSV")
    c3.info("👈 Use the **sidebar** to upload both files")

    st.markdown("### Dashboard capabilities")
    st.markdown(
        """
| Tab | Analytics |
|---|---|
| **Overview** | KPIs: Total PnL · Win Rate · Sharpe · Max Drawdown · Profit Factor |
| **Asset Analysis** | Treemap · PnL bar · Win rate · Asset × Sentiment heatmap |
| **Sentiment Impact** | Violin/box plots · Sentiment transitions · Daily overlay |
| **Trader Leaderboard** | Full risk profile · K-means clustering scatter |
| **Time Intelligence** | Rolling 7/30d MA · Day-of-week heatmap · Monthly heatmap |
| **Long vs Short** | Side split by sentiment · Performance comparison |
| **Statistical Dive** | Pearson correlation matrix · PnL distribution · Regression |
| **Leverage & Risk** | Distribution · Bucket analysis · Leverage vs PnL |
        """
    )
    st.stop()

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("---")
    st.header("🔧 Filters")

    all_assets     = sorted(df["symbol"].dropna().unique().tolist())
    all_sentiments = sorted(df["Classification"].dropna().unique().tolist())

    selected_assets = st.multiselect(
        "Assets", all_assets,
        default=all_assets[:30] if len(all_assets) > 30 else all_assets,
    )
    selected_sents = st.multiselect("Sentiment", all_sentiments, default=all_sentiments)

    min_d = df["Date"].min().date()
    max_d = df["Date"].max().date()
    date_range = st.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)

    st.markdown("---")
    rolling_win = st.slider("Rolling window (days)", 3, 30, 7, key="rolling_win")

# Apply filters
if len(date_range) == 2:
    s_date, e_date = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    mask = (
        df["symbol"].isin(selected_assets)
        & df["Classification"].isin(selected_sents)
        & df["Date"].between(s_date, e_date)
    )
    filtered = df[mask].copy()
else:
    filtered = df.copy()

if filtered.empty:
    st.warning("⚠️ No data matches current filters. Please adjust the sidebar filters.")
    st.stop()

# ── Pre-compute all analytics ────────────────────────────────────────────────
with st.spinner("Computing analytics…"):
    kpis            = compute_kpis(filtered)
    asset_pnl       = compute_asset_pnl(filtered)
    wr_by_asset     = compute_win_rate_by_asset(filtered)
    sent_pnl        = compute_sentiment_pnl(filtered)
    leaderboard     = compute_trader_leaderboard(filtered)
    daily_pnl       = compute_daily_pnl(filtered)
    sent_wr         = compute_sentiment_win_rate(filtered)
    leverage_df     = compute_leverage_analysis(filtered)
    top_by_sent     = compute_top_traders_by_sentiment(filtered)
    rolling         = compute_rolling_metrics(filtered, window=rolling_win)
    ls_split        = compute_long_short_split(filtered)
    ls_summary      = compute_long_short_summary(filtered)
    sent_heatmap_df = compute_asset_sentiment_heatmap(filtered)
    corr_matrix     = compute_correlation_matrix(filtered)
    dow_heatmap     = compute_day_of_week_heatmap(filtered)
    pnl_dist        = compute_pnl_distribution(filtered)
    clusters        = compute_trader_clusters(filtered)
    sent_trans      = compute_sentiment_transition_impact(filtered)
    monthly_hm      = compute_monthly_heatmap(filtered)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📋 Overview",
    "🪙 Asset Analysis",
    "😨 Sentiment Impact",
    "🏆 Trader Leaderboard",
    "⏱️ Time Intelligence",
    "↕️ Long vs Short",
    "🔬 Statistical Dive",
    "⚖️ Leverage & Risk",
])
(
    tab_overview, tab_assets, tab_sentiment, tab_leaderboard,
    tab_time, tab_ls, tab_stats, tab_risk,
) = tabs


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab_overview:
    st.header("Portfolio Overview")

    # ── Row 1: 5 primary KPIs (isolated containers – no DOM overlap) ──────────
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric("💰 Total PnL",     kpis["total_pnl_fmt"])
    with k2:
        st.metric("🔁 Total Trades",  kpis["total_trades_fmt"])
    with k3:
        st.metric("🎯 Win Rate",      kpis["win_rate_fmt"])
    with k4:
        st.metric("📦 Total Volume",  kpis["total_volume_fmt"])
    with k5:
        st.metric("👥 Unique Traders",kpis["unique_traders_fmt"])

    # ── Row 2: 4 advanced risk KPIs ───────────────────────────────────────────
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        st.metric("📈 Sharpe Ratio",   kpis["sharpe_fmt"],
                  delta="Good" if kpis["sharpe"] > 1 else ("Ok" if kpis["sharpe"] > 0 else "Poor"),
                  delta_color="normal")
    with r2:
        st.metric("📉 Max Drawdown",   kpis["max_drawdown_fmt"])
    with r3:
        st.metric("⚖️ Profit Factor",  kpis["profit_factor_fmt"],
                  delta="Good" if kpis["profit_factor"] > 1.5 else "Low",
                  delta_color="normal")
    with r4:
        st.metric("💵 Avg Trade PnL",  kpis["avg_trade_pnl_fmt"])

    st.markdown("---")

    # ── Cumulative PnL + daily sentiment overlay ──────────────────────────────
    st.subheader("Cumulative PnL & Sentiment Timeline")
    roll_sorted = rolling.sort_values("Date")

    fig_cum = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.55, 0.25, 0.20],
        vertical_spacing=0.04,
        subplot_titles=("Cumulative PnL", "Daily PnL", "Sentiment Level"),
    )

    # Cumulative PnL area
    fig_cum.add_trace(go.Scatter(
        x=roll_sorted["Date"], y=roll_sorted["cumulative_pnl"],
        mode="lines", fill="tozeroy", name="Cumulative PnL",
        line=dict(color="#00d4aa", width=2), fillcolor="rgba(0,212,170,0.12)",
    ), row=1, col=1)

    # Rolling MA overlay
    fig_cum.add_trace(go.Scatter(
        x=roll_sorted["Date"], y=roll_sorted[f"pnl_ma{rolling_win}"],
        mode="lines", name=f"{rolling_win}d MA",
        line=dict(color="#ff7f0e", width=1.5, dash="dot"),
    ), row=2, col=1)
    fig_cum.add_trace(go.Bar(
        x=roll_sorted["Date"], y=roll_sorted["daily_pnl"],
        name="Daily PnL",
        marker_color=[
            "#2ca02c" if v >= 0 else "#d62728" for v in roll_sorted["daily_pnl"]
        ],
    ), row=2, col=1)

    # Sentiment level line
    sent_num_map = {"Extreme Fear":1,"Fear":2,"Neutral":3,"Greed":4,"Extreme Greed":5}
    daily_sent = (
        filtered[["Date","Classification"]].drop_duplicates("Date")
        .assign(sn=lambda x: x["Classification"].map(sent_num_map))
        .sort_values("Date")
    )
    fig_cum.add_trace(go.Scatter(
        x=daily_sent["Date"], y=daily_sent["sn"],
        mode="lines+markers", name="Sentiment",
        line=dict(color="#a855f7", width=1.5),
        marker=dict(size=3),
    ), row=3, col=1)

    fig_cum.update_yaxes(tickformat="$,.3s", row=1)
    fig_cum.update_yaxes(tickformat="$,.3s", row=2)
    fig_cum.update_yaxes(
        tickvals=[1,2,3,4,5],
        ticktext=["Ext.Fear","Fear","Neutral","Greed","Ext.Greed"],
        row=3,
    )
    fig_cum.update_layout(
        height=580, hovermode="x unified", showlegend=True,
        legend=dict(orientation="h", y=1.02),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    st.plotly_chart(fig_cum, use_container_width=True)

    # ── Sentiment pie + trade count ───────────────────────────────────────────
    p1, p2 = st.columns(2)
    with p1:
        st.subheader("Sentiment Distribution")
        sc = filtered["Classification"].value_counts().reset_index()
        sc.columns = ["Sentiment","Count"]
        fig_pie = px.pie(sc, names="Sentiment", values="Count",
                         color="Sentiment", color_discrete_map=SENT_COLORS,
                         hole=0.45)
        fig_pie.update_traces(textposition="outside", textinfo="percent+label")
        fig_pie.update_layout(showlegend=False, margin=dict(l=10,r=10,t=30,b=10), height=320)
        st.plotly_chart(fig_pie, use_container_width=True)

    with p2:
        st.subheader("Daily Trade Activity")
        fig_act = px.bar(
            roll_sorted, x="Date", y="trade_count",
            color_discrete_sequence=["#636efa"],
            labels={"trade_count":"# Trades","Date":"Date"},
        )
        fig_act.update_layout(margin=dict(l=10,r=10,t=30,b=10), height=320, yaxis_tickformat=",")
        st.plotly_chart(fig_act, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — ASSET ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_assets:
    st.header("Asset-Level Performance")

    n_top = st.slider("Top N assets", 5, min(60, len(asset_pnl)), 25, key="n_assets_slider")
    top_a = asset_pnl.head(n_top)

    # ── Treemap ───────────────────────────────────────────────────────────────
    st.subheader("PnL Treemap by Asset")
    treemap_df = asset_pnl.copy()
    treemap_df["abs_pnl"] = treemap_df["closedPnl"].abs()
    treemap_df["pnl_sign"] = treemap_df["closedPnl"].apply(lambda x: "Profit" if x >= 0 else "Loss")
    fig_tree = px.treemap(
        treemap_df, path=["pnl_sign","symbol"],
        values="abs_pnl", color="closedPnl",
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        hover_data={"closedPnl":":.2f","trade_count":True},
        labels={"closedPnl":"PnL (USD)","trade_count":"# Trades"},
    )
    fig_tree.update_layout(margin=dict(l=0,r=0,t=30,b=0), height=420, coloraxis_showscale=True)
    fig_tree.update_coloraxes(colorbar_tickformat="$,.3s")
    st.plotly_chart(fig_tree, use_container_width=True)

    # ── PnL bar chart with angle fix ──────────────────────────────────────────
    st.subheader("PnL by Asset (Top N)")
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in top_a["closedPnl"]]
    fig_bar = go.Figure(go.Bar(
        x=top_a["symbol"], y=top_a["closedPnl"],
        marker_color=colors,
        text=[f"${v/1e6:.1f}M" if abs(v) >= 1e6 else f"${v/1e3:.0f}K" if abs(v) >= 1e3 else f"${v:.0f}"
              for v in top_a["closedPnl"]],
        textposition="outside",
    ))
    fig_bar.update_layout(
        xaxis=dict(tickangle=-45, automargin=True),
        yaxis=dict(tickprefix="$", tickformat=",.3s", title="Closed PnL (USD)"),
        margin=dict(l=10,r=10,t=40,b=130),
        height=500, hovermode="x",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # ── Win rate + trade count ─────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Win Rate by Asset")
        wr_top = wr_by_asset.head(25)
        fig_wr = px.bar(
            wr_top, x="win_rate", y="symbol", orientation="h",
            color="win_rate", color_continuous_scale="RdYlGn", range_color=[0,100],
            text=wr_top["win_rate"].map(lambda x: f"{x:.1f}%"),
            labels={"win_rate":"Win Rate (%)","symbol":"Asset"},
        )
        fig_wr.update_traces(textposition="outside")
        fig_wr.update_layout(
            coloraxis_showscale=False, height=520,
            yaxis=dict(autorange="reversed"),
            margin=dict(l=10,r=10,t=30,b=10),
        )
        st.plotly_chart(fig_wr, use_container_width=True)

    with c2:
        st.subheader("Trade Count by Asset")
        tc_top = asset_pnl.head(25)
        fig_tc = px.bar(
            tc_top, x="trade_count", y="symbol", orientation="h",
            color="trade_count", color_continuous_scale="Blues",
            text=tc_top["trade_count"].map(lambda x: f"{x:,}"),
            labels={"trade_count":"# Trades","symbol":"Asset"},
        )
        fig_tc.update_traces(textposition="outside")
        fig_tc.update_layout(
            coloraxis_showscale=False, height=520,
            yaxis=dict(autorange="reversed"),
            margin=dict(l=10,r=10,t=30,b=10),
        )
        st.plotly_chart(fig_tc, use_container_width=True)

    # ── Asset × Sentiment heatmap ─────────────────────────────────────────────
    if not sent_heatmap_df.empty:
        st.subheader("Asset × Sentiment Avg PnL Heatmap")
        fig_hm = px.imshow(
            sent_heatmap_df,
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            aspect="auto",
            labels={"x":"Sentiment","y":"Asset","color":"Avg PnL (USD)"},
            text_auto=".0f",
        )
        fig_hm.update_layout(
            margin=dict(l=10,r=10,t=30,b=10),
            height=max(300, len(sent_heatmap_df) * 22),
            coloraxis_colorbar=dict(tickformat="$,.0f"),
            xaxis_tickangle=-30,
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    # ── PnL vs Win Rate bubble ────────────────────────────────────────────────
    st.subheader("PnL vs Win Rate Bubble Chart")
    bubble = asset_pnl.merge(wr_by_asset[["symbol","win_rate"]], on="symbol", how="left")
    fig_bub = px.scatter(
        bubble, x="win_rate", y="closedPnl",
        size=bubble["trade_count"].clip(lower=1), color="closedPnl",
        color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
        hover_name="symbol", size_max=60,
        labels={"win_rate":"Win Rate (%)","closedPnl":"Closed PnL","trade_count":"# Trades"},
    )
    fig_bub.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig_bub.add_vline(x=50, line_dash="dash", line_color="gray", opacity=0.5)
    fig_bub.update_layout(
        margin=dict(l=10,r=10,t=30,b=10), height=420,
        yaxis_tickformat="$,.3s", coloraxis_showscale=False,
    )
    st.plotly_chart(fig_bub, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — SENTIMENT IMPACT
# ═══════════════════════════════════════════════════════════════════════════════
with tab_sentiment:
    st.header("Market Sentiment Impact Analysis")

    # ── Violin plot: PnL distribution by sentiment ────────────────────────────
    st.subheader("PnL Distribution by Sentiment (Violin + Box)")
    if not pnl_dist.empty:
        pnl_dist_ord = pnl_dist.copy()
        pnl_dist_ord["Classification"] = pd.Categorical(
            pnl_dist_ord["Classification"], categories=SENT_ORDER, ordered=True
        )
        pnl_dist_ord = pnl_dist_ord.sort_values("Classification")
        fig_vio = go.Figure()
        for sent in SENT_ORDER:
            sub = pnl_dist_ord[pnl_dist_ord["Classification"] == sent]["closedPnl"]
            if sub.empty:
                continue
            fig_vio.add_trace(go.Violin(
                y=sub, name=sent, box_visible=True, meanline_visible=True,
                fillcolor=SENT_COLORS.get(sent,"#7f7f7f"),
                opacity=0.7, line_color="white",
            ))
        fig_vio.update_layout(
            yaxis=dict(title="Trade PnL (USD)", tickformat="$,.3s"),
            violinmode="overlay", showlegend=True,
            margin=dict(l=10,r=10,t=30,b=10), height=440,
        )
        st.plotly_chart(fig_vio, use_container_width=True)

    # ── Avg PnL + Win Rate side by side ───────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Avg PnL per Trade by Sentiment")
        sp = sent_pnl.copy()
        sp["Classification"] = pd.Categorical(sp["Classification"], categories=SENT_ORDER, ordered=True)
        sp = sp.sort_values("Classification")
        fig_sp = px.bar(
            sp, x="Classification", y="avg_pnl",
            color="avg_pnl", color_continuous_scale="RdYlGn",
            text=sp["avg_pnl"].map(lambda x: f"${x:,.2f}"),
            labels={"avg_pnl":"Avg PnL / Trade (USD)","Classification":"Sentiment"},
        )
        fig_sp.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_sp.update_traces(textposition="outside")
        fig_sp.update_layout(
            coloraxis_showscale=False, margin=dict(l=10,r=10,t=30,b=10), height=380,
        )
        st.plotly_chart(fig_sp, use_container_width=True)

    with c2:
        st.subheader("Win Rate by Sentiment")
        swr = sent_wr.copy()
        swr["Classification"] = pd.Categorical(swr["Classification"], categories=SENT_ORDER, ordered=True)
        swr = swr.sort_values("Classification")
        fig_swr = px.bar(
            swr, x="Classification", y="win_rate",
            color="win_rate", color_continuous_scale="RdYlGn", range_color=[0,100],
            text=swr["win_rate"].map(lambda x: f"{x:.1f}%"),
            labels={"win_rate":"Win Rate (%)","Classification":"Sentiment"},
        )
        fig_swr.update_traces(textposition="outside")
        fig_swr.update_layout(
            coloraxis_showscale=False, margin=dict(l=10,r=10,t=30,b=10), height=380,
        )
        st.plotly_chart(fig_swr, use_container_width=True)

    # ── Sentiment transition impact ───────────────────────────────────────────
    st.subheader("Sentiment Transition Impact on PnL")
    if not sent_trans.empty:
        fig_trans = px.bar(
            sent_trans, x="transition", y="avg_pnl",
            color="avg_pnl", color_continuous_scale="RdYlGn",
            text=sent_trans["avg_pnl"].map(lambda x: f"${x:,.2f}"),
            labels={"transition":"Sentiment Direction","avg_pnl":"Avg Daily PnL (USD)"},
            hover_data={"days":True,"total_pnl":":.2f"},
        )
        fig_trans.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_trans.update_traces(textposition="outside")
        fig_trans.update_layout(
            coloraxis_showscale=False, margin=dict(l=10,r=10,t=30,b=10), height=360,
        )
        st.plotly_chart(fig_trans, use_container_width=True)

    # ── Top assets per sentiment (faceted) ────────────────────────────────────
    if not top_by_sent.empty:
        st.subheader("Top Assets per Sentiment Class")
        fig_fac = px.bar(
            top_by_sent, x="symbol", y="closedPnl", facet_col="Classification",
            facet_col_wrap=3,
            color="closedPnl", color_continuous_scale="RdYlGn",
            labels={"closedPnl":"PnL (USD)","symbol":"Asset"},
        )
        fig_fac.update_xaxes(tickangle=-45)
        fig_fac.update_layout(
            height=540, margin=dict(l=10,r=10,t=60,b=80),
            yaxis_tickformat="$,.3s", coloraxis_showscale=False,
        )
        st.plotly_chart(fig_fac, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — TRADER LEADERBOARD
# ═══════════════════════════════════════════════════════════════════════════════
with tab_leaderboard:
    st.header("Trader Leaderboard & Risk Profile")

    n_tr = st.slider("Show top N traders", 10, min(100, len(leaderboard)), 30, key="n_traders")
    top_lb = leaderboard.head(n_tr)

    # ── Styled table ──────────────────────────────────────────────────────────
    disp = top_lb.copy()
    disp["closedPnl"]     = disp["closedPnl"].map(lambda x: f"${x:,.2f}")
    disp["total_volume"]  = disp["total_volume"].map(lambda x: f"${x:,.0f}")
    disp["win_rate"]      = disp["win_rate"].map(lambda x: f"{x:.1f}%")
    disp["sharpe"]        = disp["sharpe"].map(lambda x: f"{x:.2f}")
    disp["max_drawdown"]  = disp["max_drawdown"].map(lambda x: f"{x:.1f}%")
    disp["profit_factor"] = disp["profit_factor"].map(lambda x: f"{x:.2f}x")
    disp["trade_count"]   = disp["trade_count"].map(lambda x: f"{x:,}")
    disp["avg_trade_pnl"] = disp["avg_trade_pnl"].map(lambda x: f"${x:,.2f}")
    disp.index = range(1, len(disp)+1)
    disp.index.name = "Rank"

    st.dataframe(
        disp.rename(columns={
            "account":"Trader","closedPnl":"PnL","total_volume":"Volume",
            "win_rate":"Win Rate","sharpe":"Sharpe","max_drawdown":"Max DD",
            "profit_factor":"Profit Factor","trade_count":"Trades",
            "avg_trade_pnl":"Avg Trade PnL",
        }),
        use_container_width=True,
        height=400,
    )

    # ── PnL bar coloured by Sharpe ────────────────────────────────────────────
    st.subheader("PnL Coloured by Sharpe Ratio")
    fig_lb_pnl = px.bar(
        top_lb, x="account", y="closedPnl",
        color="sharpe", color_continuous_scale="RdYlGn",
        text=top_lb["closedPnl"].map(lambda x: f"${x/1e3:.0f}K" if abs(x) >= 1e3 else f"${x:.0f}"),
        labels={"closedPnl":"Closed PnL (USD)","account":"Trader","sharpe":"Sharpe"},
    )
    fig_lb_pnl.update_xaxes(tickangle=-45, automargin=True)
    fig_lb_pnl.update_yaxes(tickformat="$,.3s")
    fig_lb_pnl.update_traces(textposition="outside")
    fig_lb_pnl.update_layout(
        margin=dict(l=10,r=10,t=30,b=130), height=500,
        coloraxis_colorbar=dict(title="Sharpe"),
    )
    st.plotly_chart(fig_lb_pnl, use_container_width=True)

    # ── Trader clustering scatter ─────────────────────────────────────────────
    st.subheader("Trader Clusters (K-Means on PnL · Win Rate · Volume)")
    if "cluster_label" in clusters.columns:
        fig_cls = px.scatter(
            clusters, x="win_rate", y="closedPnl",
            size=clusters["trade_count"].clip(lower=1),
            color="cluster_label",
            hover_name="account",
            size_max=40,
            labels={"win_rate":"Win Rate (%)","closedPnl":"Closed PnL (USD)","cluster_label":"Cluster"},
        )
        fig_cls.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        fig_cls.add_vline(x=50, line_dash="dash", line_color="gray", opacity=0.5)
        fig_cls.update_layout(
            margin=dict(l=10,r=10,t=30,b=10), height=460,
            yaxis_tickformat="$,.3s",
        )
        st.plotly_chart(fig_cls, use_container_width=True)

        st.subheader("Cluster Summary")
        cls_summary = (
            clusters.groupby("cluster_label").agg(
                traders=("account","count"),
                avg_pnl=("closedPnl","mean"),
                avg_win_rate=("win_rate","mean"),
                avg_sharpe=("sharpe","mean"),
            ).reset_index()
        )
        cls_summary["avg_pnl"]      = cls_summary["avg_pnl"].map(lambda x: f"${x:,.2f}")
        cls_summary["avg_win_rate"] = cls_summary["avg_win_rate"].map(lambda x: f"{x:.1f}%")
        cls_summary["avg_sharpe"]   = cls_summary["avg_sharpe"].map(lambda x: f"{x:.2f}")
        st.dataframe(cls_summary.rename(columns={
            "cluster_label":"Cluster","traders":"# Traders",
            "avg_pnl":"Avg PnL","avg_win_rate":"Avg Win Rate","avg_sharpe":"Avg Sharpe",
        }), use_container_width=True)

    # ── Export leaderboard ────────────────────────────────────────────────────
    st.download_button(
        "⬇️ Export Leaderboard CSV",
        data=leaderboard.to_csv(index=False).encode(),
        file_name="trader_leaderboard.csv",
        mime="text/csv",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — TIME INTELLIGENCE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_time:
    st.header("Time Intelligence")

    # ── Rolling metrics ───────────────────────────────────────────────────────
    st.subheader(f"Rolling {rolling_win}-Day PnL & Win Rate")
    roll = rolling.sort_values("Date")
    fig_roll = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.6,0.4],
        subplot_titles=("Daily PnL + Rolling MAs","Rolling Win Rate"),
        vertical_spacing=0.06,
    )
    fig_roll.add_trace(go.Bar(
        x=roll["Date"], y=roll["daily_pnl"], name="Daily PnL",
        marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in roll["daily_pnl"]],
    ), row=1, col=1)
    fig_roll.add_trace(go.Scatter(
        x=roll["Date"], y=roll[f"pnl_ma{rolling_win}"],
        name=f"{rolling_win}d MA", line=dict(color="#ff7f0e", width=2),
    ), row=1, col=1)
    fig_roll.add_trace(go.Scatter(
        x=roll["Date"], y=roll["pnl_ma30"],
        name="30d MA", line=dict(color="#1f77b4", width=2, dash="dot"),
    ), row=1, col=1)
    if f"wr_ma{rolling_win}" in roll.columns:
        fig_roll.add_trace(go.Scatter(
            x=roll["Date"], y=roll[f"wr_ma{rolling_win}"],
            name=f"{rolling_win}d Win Rate", fill="tozeroy",
            line=dict(color="#9467bd", width=2), fillcolor="rgba(148,103,189,0.15)",
        ), row=2, col=1)
    fig_roll.update_yaxes(tickformat="$,.3s", row=1)
    fig_roll.update_yaxes(title_text="Win Rate (%)", row=2)
    fig_roll.update_layout(
        height=520, hovermode="x unified",
        margin=dict(l=10,r=10,t=60,b=10),
    )
    st.plotly_chart(fig_roll, use_container_width=True)

    # ── Day-of-week heatmap ───────────────────────────────────────────────────
    st.subheader("Avg PnL by Day of Week × Sentiment")
    if not dow_heatmap.empty:
        pivot_dow = dow_heatmap.pivot(index="day_of_week", columns="Classification", values="closedPnl").fillna(0)
        # reorder columns if possible
        ordered_cols = [c for c in SENT_ORDER if c in pivot_dow.columns]
        pivot_dow = pivot_dow[ordered_cols] if ordered_cols else pivot_dow

        fig_dow = px.imshow(
            pivot_dow,
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            aspect="auto",
            text_auto=".0f",
            labels={"x":"Sentiment","y":"Day of Week","color":"Avg PnL"},
        )
        fig_dow.update_layout(
            margin=dict(l=10,r=10,t=30,b=10), height=340,
            coloraxis_colorbar=dict(tickformat="$,.0f"),
            xaxis_tickangle=-30,
        )
        st.plotly_chart(fig_dow, use_container_width=True)

    # ── Monthly PnL heatmap ───────────────────────────────────────────────────
    if not monthly_hm.empty:
        st.subheader("Monthly PnL Heatmap (Year × Month)")
        month_names = {
            "01":"Jan","02":"Feb","03":"Mar","04":"Apr",
            "05":"May","06":"Jun","07":"Jul","08":"Aug",
            "09":"Sep","10":"Oct","11":"Nov","12":"Dec",
        }
        monthly_hm.columns = [month_names.get(c, c) for c in monthly_hm.columns]
        fig_mon = px.imshow(
            monthly_hm,
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            aspect="auto",
            text_auto=".0f",
            labels={"x":"Month","y":"Year","color":"PnL (USD)"},
        )
        fig_mon.update_layout(
            margin=dict(l=10,r=10,t=30,b=10), height=280,
            coloraxis_colorbar=dict(tickformat="$,.0f"),
        )
        st.plotly_chart(fig_mon, use_container_width=True)

    # ── Trade count heatmap ───────────────────────────────────────────────────
    st.subheader("Cumulative Trade Count Over Time")
    fig_cum_tc = go.Figure(go.Scatter(
        x=roll["Date"], y=roll["cumulative_trade_count"],
        mode="lines", fill="tozeroy",
        line=dict(color="#636efa", width=2),
        fillcolor="rgba(99,110,250,0.15)",
        name="Cumulative Trades",
    ))
    fig_cum_tc.update_layout(
        yaxis=dict(title="Cumulative Trades", tickformat=","),
        margin=dict(l=10,r=10,t=30,b=10), height=280,
    )
    st.plotly_chart(fig_cum_tc, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — LONG vs SHORT
# ═══════════════════════════════════════════════════════════════════════════════
with tab_ls:
    st.header("Long vs Short Performance")

    if ls_summary.empty:
        st.info("No 'side' column found in the dataset. This tab requires a Buy/Sell/Long/Short column.")
    else:
        # ── Summary KPI cards ─────────────────────────────────────────────────
        cols = st.columns(len(ls_summary))
        for i, row in ls_summary.iterrows():
            with cols[i]:
                with st.container():
                    st.markdown(f"#### {'🟢' if row['side'] in ('Buy','Long') else '🔴'} {row['side']}")
                    st.metric("Total PnL",    f"${row['total_pnl']:,.2f}")
                    st.metric("Win Rate",     f"{row['win_rate']:.1f}%")
                    st.metric("Avg Trade",    f"${row['avg_pnl']:,.2f}")
                    st.metric("# Trades",     f"{row['trade_count']:,}")
                    st.metric("Profit Factor",f"{row['profit_factor']:.2f}x")

        st.markdown("---")

        # ── PnL by side + sentiment grouped bar ───────────────────────────────
        if not ls_split.empty:
            st.subheader("PnL by Side × Sentiment")
            ls_ord = ls_split.copy()
            ls_ord["Classification"] = pd.Categorical(
                ls_ord["Classification"], categories=SENT_ORDER, ordered=True
            )
            ls_ord = ls_ord.sort_values(["side","Classification"])
            fig_ls = px.bar(
                ls_ord, x="Classification", y="total_pnl",
                color="side", barmode="group",
                color_discrete_map={"Buy":"#2ca02c","Sell":"#d62728",
                                    "Long":"#2ca02c","Short":"#d62728"},
                labels={"total_pnl":"Total PnL (USD)","Classification":"Sentiment","side":"Side"},
                text_auto=".2s",
            )
            fig_ls.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_ls.update_layout(
                yaxis_tickformat="$,.3s", margin=dict(l=10,r=10,t=30,b=10), height=420,
            )
            st.plotly_chart(fig_ls, use_container_width=True)

            st.subheader("Trade Count by Side × Sentiment")
            fig_ls_tc = px.bar(
                ls_ord, x="Classification", y="trade_count",
                color="side", barmode="group",
                color_discrete_map={"Buy":"#2ca02c","Sell":"#d62728",
                                    "Long":"#2ca02c","Short":"#d62728"},
                labels={"trade_count":"# Trades","Classification":"Sentiment","side":"Side"},
                text_auto=",",
            )
            fig_ls_tc.update_layout(
                yaxis_tickformat=",", margin=dict(l=10,r=10,t=30,b=10), height=380,
            )
            st.plotly_chart(fig_ls_tc, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 7 — STATISTICAL DIVE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_stats:
    st.header("Statistical Deep-Dive")

    # ── Correlation matrix ────────────────────────────────────────────────────
    st.subheader("Pearson Correlation Matrix (Daily Metrics)")
    if not corr_matrix.empty and corr_matrix.shape[0] > 1:
        fig_corr = px.imshow(
            corr_matrix,
            color_continuous_scale="RdBu_r",
            color_continuous_midpoint=0,
            zmin=-1, zmax=1,
            aspect="auto",
            text_auto=".2f",
            labels={"color":"Correlation"},
        )
        fig_corr.update_layout(
            margin=dict(l=10,r=10,t=30,b=10),
            height=400,
            xaxis_tickangle=-30,
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        with st.expander("📖 How to read the correlation matrix"):
            st.markdown(
                "**+1.0** = perfect positive correlation · **−1.0** = perfect negative · "
                "**0** = no linear relationship. "
                "`sentiment_score` (1=Extreme Fear … 5=Extreme Greed) shows whether "
                "bullish sentiment days coincide with better PnL metrics."
            )
    else:
        st.info("Insufficient daily data for correlation analysis.")

    # ── PnL distribution histogram ────────────────────────────────────────────
    st.subheader("PnL Distribution (per trade window)")
    if not pnl_dist.empty:
        fig_hist = px.histogram(
            pnl_dist, x="closedPnl", color="Classification",
            color_discrete_map=SENT_COLORS,
            nbins=80, barmode="overlay", opacity=0.65,
            marginal="box",
            labels={"closedPnl":"Closed PnL (USD)","Classification":"Sentiment"},
        )
        fig_hist.update_layout(
            xaxis_tickformat="$,.0f",
            margin=dict(l=10,r=10,t=30,b=10), height=460,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # ── Summary statistics table ──────────────────────────────────────────────
    st.subheader("Descriptive Statistics by Sentiment")
    if not pnl_dist.empty:
        desc = (
            pnl_dist.groupby("Classification")["closedPnl"]
            .describe(percentiles=[0.25, 0.5, 0.75])
            .round(2)
        )
        st.dataframe(desc.style.format("${:,.2f}", subset=desc.columns), use_container_width=True)

    # ── Linear regression: sentiment score → avg daily PnL ───────────────────
    st.subheader("Regression: Sentiment Score → Daily PnL")
    sent_num_map2 = {"Extreme Fear":1,"Fear":2,"Neutral":3,"Greed":4,"Extreme Greed":5}
    reg_df = (
        filtered[["Date","Classification","closedPnl"]]
        .assign(sent_score=filtered["Classification"].map(sent_num_map2))
        .dropna(subset=["sent_score"])
        .groupby(["Date","sent_score"])["closedPnl"].sum().reset_index()
    )
    if len(reg_df) >= 5:
        from scipy.stats import linregress
        slope, intercept, r_value, p_value, std_err = linregress(
            reg_df["sent_score"], reg_df["closedPnl"]
        )
        x_line = np.linspace(1, 5, 100)
        y_line = slope * x_line + intercept

        fig_reg = go.Figure()
        fig_reg.add_trace(go.Scatter(
            x=reg_df["sent_score"], y=reg_df["closedPnl"],
            mode="markers", name="Daily observations",
            marker=dict(
                color=reg_df["sent_score"], colorscale="RdYlGn",
                size=6, opacity=0.6,
            ),
        ))
        fig_reg.add_trace(go.Scatter(
            x=x_line, y=y_line,
            mode="lines", name=f"Regression (R²={r_value**2:.3f}, p={p_value:.4f})",
            line=dict(color="#ff7f0e", width=2),
        ))
        fig_reg.update_layout(
            xaxis=dict(
                title="Sentiment Score (1=Ext.Fear … 5=Ext.Greed)",
                tickvals=[1,2,3,4,5],
                ticktext=["Ext.Fear","Fear","Neutral","Greed","Ext.Greed"],
            ),
            yaxis=dict(title="Daily PnL (USD)", tickformat="$,.3s"),
            margin=dict(l=10,r=10,t=30,b=10), height=400,
        )
        st.plotly_chart(fig_reg, use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Slope",      f"${slope:,.2f}")
        c2.metric("R² Score",   f"{r_value**2:.4f}")
        c3.metric("p-value",    f"{p_value:.4f}")
        c4.metric("Std Error",  f"{std_err:.4f}")
        if p_value < 0.05:
            st.success(f"✅ Statistically significant (p<0.05). Sentiment explains "
                       f"{r_value**2*100:.1f}% of PnL variance.")
        else:
            st.warning("⚠️ Not statistically significant at 5% level.")

    # ── Export filtered data ──────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Export Filtered Dataset")
    st.download_button(
        "⬇️ Download Filtered Data CSV",
        data=filtered.to_csv(index=False).encode(),
        file_name="hyperliquid_filtered.csv",
        mime="text/csv",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 8 — LEVERAGE & RISK
# ═══════════════════════════════════════════════════════════════════════════════
with tab_risk:
    st.header("Leverage & Risk Analysis")

    if leverage_df.empty:
        st.info("No leverage data found in the current dataset/filters.")
    else:
        r1, r2, r3 = st.columns(3)
        with r1:
            avg_lev = leverage_df["leverage"].mean()
            st.metric("Avg Leverage", f"{avg_lev:.1f}x")
        with r2:
            med_lev = leverage_df["leverage"].median()
            st.metric("Median Leverage", f"{med_lev:.1f}x")
        with r3:
            max_lev = leverage_df["leverage"].max()
            st.metric("Max Leverage", f"{max_lev:.0f}x")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Leverage Distribution")
            fig_lhist = px.histogram(
                leverage_df, x="leverage", nbins=40,
                color_discrete_sequence=["#636efa"],
                labels={"leverage":"Leverage (x)"},
                marginal="violin",
            )
            fig_lhist.update_layout(margin=dict(l=10,r=10,t=30,b=10), height=380)
            st.plotly_chart(fig_lhist, use_container_width=True)

        with c2:
            st.subheader("Avg PnL by Leverage Bucket")
            bkt = (
                leverage_df.groupby("leverage_bucket", observed=True)["closedPnl"]
                .mean().reset_index().rename(columns={"closedPnl":"avg_pnl"})
            )
            fig_bkt = px.bar(
                bkt, x="leverage_bucket", y="avg_pnl",
                color="avg_pnl", color_continuous_scale="RdYlGn",
                text=bkt["avg_pnl"].map(lambda x: f"${x:,.2f}"),
                labels={"leverage_bucket":"Leverage Bucket","avg_pnl":"Avg PnL (USD)"},
            )
            fig_bkt.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_bkt.update_traces(textposition="outside")
            fig_bkt.update_layout(
                coloraxis_showscale=False, yaxis_tickformat="$,.3s",
                margin=dict(l=10,r=10,t=30,b=10), height=380,
            )
            st.plotly_chart(fig_bkt, use_container_width=True)

        st.subheader("Leverage vs PnL (coloured by Sentiment)")
        fig_lscat = px.scatter(
            leverage_df, x="leverage", y="closedPnl",
            color="Classification", color_discrete_map=SENT_COLORS,
            opacity=0.55,
            hover_data=["account","symbol"],
            labels={"leverage":"Leverage (x)","closedPnl":"Closed PnL (USD)"},
        )
        fig_lscat.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.4)
        fig_lscat.update_layout(
            yaxis_tickformat="$,.3s",
            margin=dict(l=10,r=10,t=30,b=10), height=440,
        )
        st.plotly_chart(fig_lscat, use_container_width=True)

        st.subheader("Win Rate by Leverage Bucket")
        def _wr(s): return round((s > 0).sum() / len(s) * 100, 2) if len(s) else 0
        wr_bkt = (
            leverage_df.groupby("leverage_bucket", observed=True)["closedPnl"]
            .apply(_wr).reset_index().rename(columns={"closedPnl":"win_rate"})
        )
        fig_wrbkt = px.bar(
            wr_bkt, x="leverage_bucket", y="win_rate",
            color="win_rate", color_continuous_scale="RdYlGn", range_color=[0,100],
            text=wr_bkt["win_rate"].map(lambda x: f"{x:.1f}%"),
            labels={"leverage_bucket":"Leverage Bucket","win_rate":"Win Rate (%)"},
        )
        fig_wrbkt.update_traces(textposition="outside")
        fig_wrbkt.update_layout(
            coloraxis_showscale=False, margin=dict(l=10,r=10,t=30,b=10), height=360,
        )
        st.plotly_chart(fig_wrbkt, use_container_width=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Hyperliquid Trader Intelligence Dashboard · "
    "Hyperliquid Historical Fills + Bitcoin Fear/Greed Index · "
    "Built with Streamlit & Plotly"
)
