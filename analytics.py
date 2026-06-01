"""
Advanced analytics engine for the Hyperliquid Trader & Sentiment Dashboard.

Implements:
  - Corrected win-rate (aggregated trade windows, not raw fills)
  - Sharpe ratio, Profit Factor, Max Drawdown per trader
  - Rolling PnL / win-rate time series
  - Long vs Short performance split
  - Trader K-means clustering
  - Correlation matrix between sentiment & performance metrics
  - Day-of-week / hour-of-day heatmap data
  - Sentiment transition analysis
"""

import pandas as pd
import numpy as np
from scipy import stats as sp_stats


# ── Internal helpers ──────────────────────────────────────────────────────────

def _aggregate_trades(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse raw fill logs into unique (account, symbol, Date) trade windows.
    Summing closedPnl per window gives the net P&L for that trade, preventing
    multi-fill inflation of win counts.
    """
    if df.empty:
        return df

    agg_dict: dict = {"closedPnl": ("closedPnl", "sum"), "trade_count": ("closedPnl", "count")}
    if "size"            in df.columns: agg_dict["size"]            = ("size", "sum")
    if "execution_price" in df.columns: agg_dict["execution_price"] = ("execution_price", "mean")
    if "leverage"        in df.columns: agg_dict["leverage"]        = ("leverage", "mean")
    if "Classification"  in df.columns: agg_dict["Classification"]  = ("Classification", "first")
    if "side"            in df.columns: agg_dict["side"]            = ("side", "first")

    return (
        df.groupby(["account", "symbol", "Date"], observed=True, sort=False)
        .agg(**agg_dict)
        .reset_index()
    )


def _win_rate(series: pd.Series) -> float:
    total = len(series)
    return round((series > 0).sum() / total * 100, 2) if total else 0.0


def _sharpe(pnl_series: pd.Series, risk_free: float = 0.0) -> float:
    """Annualised Sharpe ratio from a daily PnL series (252 trading days)."""
    if len(pnl_series) < 2:
        return 0.0
    excess = pnl_series - risk_free
    std = excess.std(ddof=1)
    return round(float(excess.mean() / std * np.sqrt(252)), 3) if std else 0.0


def _max_drawdown(pnl_series: pd.Series) -> float:
    """Maximum drawdown (%) of a cumulative PnL curve."""
    cumulative = pnl_series.cumsum()
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max)
    max_dd = drawdown.min()
    peak = rolling_max[drawdown.idxmin()] if not drawdown.empty else 1
    if peak == 0:
        return 0.0
    return round(float(max_dd / abs(peak)) * 100, 2)


def _profit_factor(pnl_series: pd.Series) -> float:
    """Gross profit / Gross loss. Returns inf if no losses."""
    gross_profit = pnl_series[pnl_series > 0].sum()
    gross_loss   = pnl_series[pnl_series < 0].abs().sum()
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return round(float(gross_profit / gross_loss), 3)


# ── Public API ────────────────────────────────────────────────────────────────

def compute_kpis(df: pd.DataFrame) -> dict:
    """Top-line KPIs for the Overview tab with advanced risk metrics."""
    trades = _aggregate_trades(df)
    daily  = trades.groupby("Date", observed=True)["closedPnl"].sum()

    total_pnl     = float(df["closedPnl"].sum())
    total_trades  = len(trades)
    win_rate      = _win_rate(trades["closedPnl"])
    unique_traders= int(df["account"].nunique()) if "account" in df.columns else 0
    sharpe        = _sharpe(daily)
    max_dd        = _max_drawdown(daily)
    pf            = _profit_factor(trades["closedPnl"])
    avg_trade_pnl = float(trades["closedPnl"].mean()) if total_trades else 0.0

    if "size" in df.columns and "execution_price" in df.columns:
        vol = float((df["size"].abs() * df["execution_price"].abs()).sum())
    else:
        vol = float(df["closedPnl"].abs().sum())

    return dict(
        total_pnl=total_pnl,      total_pnl_fmt=f"${total_pnl:,.2f}",
        total_trades=total_trades, total_trades_fmt=f"{total_trades:,}",
        win_rate=win_rate,         win_rate_fmt=f"{win_rate:.1f}%",
        total_volume=vol,          total_volume_fmt=f"${vol:,.0f}",
        unique_traders=unique_traders, unique_traders_fmt=f"{unique_traders:,}",
        sharpe=sharpe,             sharpe_fmt=f"{sharpe:.2f}",
        max_drawdown=max_dd,       max_drawdown_fmt=f"{max_dd:.1f}%",
        profit_factor=pf,          profit_factor_fmt=f"{pf:.2f}x",
        avg_trade_pnl=avg_trade_pnl, avg_trade_pnl_fmt=f"${avg_trade_pnl:,.2f}",
    )


def compute_asset_pnl(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["symbol","closedPnl","trade_count"])
    trades = _aggregate_trades(df)
    return (
        trades.groupby("symbol", observed=True)
        .agg(closedPnl=("closedPnl","sum"), trade_count=("closedPnl","count"))
        .reset_index()
        .sort_values("closedPnl", ascending=False)
    )


def compute_win_rate_by_asset(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["symbol","win_rate"])
    trades = _aggregate_trades(df)
    return (
        trades.groupby("symbol", observed=True)["closedPnl"]
        .apply(_win_rate).reset_index()
        .rename(columns={"closedPnl":"win_rate"})
        .sort_values("win_rate", ascending=False)
    )


def compute_sentiment_pnl(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Classification","avg_pnl","total_pnl","trade_count"])
    trades = _aggregate_trades(df)
    return (
        trades.groupby("Classification", observed=True)
        .agg(avg_pnl=("closedPnl","mean"), total_pnl=("closedPnl","sum"),
             trade_count=("closedPnl","count"))
        .reset_index()
    )


def compute_sentiment_win_rate(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Classification","win_rate"])
    trades = _aggregate_trades(df)
    return (
        trades.groupby("Classification", observed=True)["closedPnl"]
        .apply(_win_rate).reset_index()
        .rename(columns={"closedPnl":"win_rate"})
    )


def compute_trader_leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    """Rank traders with full risk metrics: PnL, win rate, Sharpe, drawdown, profit factor."""
    if df.empty or "account" not in df.columns:
        return pd.DataFrame()
    trades = _aggregate_trades(df)

    results = []
    for acc, grp in trades.groupby("account", observed=True):
        daily_pnl = grp.groupby("Date", observed=True)["closedPnl"].sum()
        vol_col   = (df[df["account"] == acc]["closedPnl"].abs().sum()
                     if "size" not in df.columns
                     else (df[df["account"] == acc]["size"].abs()
                           * df[df["account"] == acc]["execution_price"].abs()).sum())
        results.append(dict(
            account=acc,
            closedPnl     = float(grp["closedPnl"].sum()),
            trade_count   = len(grp),
            win_rate      = _win_rate(grp["closedPnl"]),
            sharpe        = _sharpe(daily_pnl),
            max_drawdown  = _max_drawdown(daily_pnl),
            profit_factor = _profit_factor(grp["closedPnl"]),
            total_volume  = float(vol_col),
            avg_trade_pnl = float(grp["closedPnl"].mean()),
        ))

    lb = pd.DataFrame(results).sort_values("closedPnl", ascending=False).reset_index(drop=True)
    return lb


def compute_daily_pnl(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Date","daily_pnl","trade_count"])
    trades = _aggregate_trades(df)
    return (
        trades.groupby("Date", observed=True)
        .agg(daily_pnl=("closedPnl","sum"), trade_count=("closedPnl","count"))
        .reset_index().sort_values("Date")
    )


def compute_rolling_metrics(df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Rolling win rate and PnL for trend analysis."""
    daily = compute_daily_pnl(df).set_index("Date").sort_index()
    trades = _aggregate_trades(df)

    daily_wr = (
        trades.groupby("Date", observed=True)["closedPnl"]
        .apply(_win_rate).rename("win_rate").reset_index()
        .set_index("Date").sort_index()
    )

    combined = daily.join(daily_wr, how="left")
    combined[f"pnl_ma{window}"]      = combined["daily_pnl"].rolling(window, min_periods=1).mean()
    combined[f"wr_ma{window}"]       = combined["win_rate"].rolling(window, min_periods=1).mean()
    combined["pnl_ma30"]             = combined["daily_pnl"].rolling(30, min_periods=1).mean()
    combined["cumulative_pnl"]       = combined["daily_pnl"].cumsum()
    combined["cumulative_trade_count"] = combined["trade_count"].cumsum()
    return combined.reset_index()


def compute_long_short_split(df: pd.DataFrame) -> pd.DataFrame:
    """Performance split by trade side (Long / Short)."""
    if df.empty or "side" not in df.columns:
        return pd.DataFrame()
    trades = _aggregate_trades(df)
    if "side" not in trades.columns:
        return pd.DataFrame()

    trades["side_clean"] = trades["side"].str.strip().str.title()
    result = (
        trades.groupby(["side_clean", "Classification"], observed=True)
        .agg(total_pnl=("closedPnl","sum"), trade_count=("closedPnl","count"),
             avg_pnl=("closedPnl","mean"))
        .reset_index().rename(columns={"side_clean":"side"})
    )
    return result


def compute_long_short_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "side" not in df.columns:
        return pd.DataFrame()
    trades = _aggregate_trades(df)
    if "side" not in trades.columns:
        return pd.DataFrame()
    trades["side_clean"] = trades["side"].str.strip().str.title()
    rows = []
    for side, grp in trades.groupby("side_clean", observed=True):
        rows.append(dict(
            side=side,
            total_pnl    = float(grp["closedPnl"].sum()),
            trade_count  = len(grp),
            win_rate     = _win_rate(grp["closedPnl"]),
            avg_pnl      = float(grp["closedPnl"].mean()),
            profit_factor= _profit_factor(grp["closedPnl"]),
        ))
    return pd.DataFrame(rows)


def compute_leverage_analysis(df: pd.DataFrame) -> pd.DataFrame:
    if "leverage" not in df.columns:
        return pd.DataFrame()
    lev_df = df[["account","symbol","Date","closedPnl","leverage","Classification"]].copy()
    lev_df = lev_df.dropna(subset=["leverage"])
    lev_df["leverage"] = pd.to_numeric(lev_df["leverage"], errors="coerce")
    lev_df = lev_df.dropna(subset=["leverage"])
    if lev_df.empty:
        return pd.DataFrame()
    max_lev = lev_df["leverage"].max()
    bins   = [0, 2, 5, 10, 20, 50, max(max_lev + 1, 51)]
    labels = ["1-2x","2-5x","5-10x","10-20x","20-50x","50x+"]
    lev_df["leverage_bucket"] = pd.cut(lev_df["leverage"], bins=bins, labels=labels, right=True)
    return lev_df


def compute_top_traders_by_sentiment(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    trades = _aggregate_trades(df)
    result = (
        trades.groupby(["Classification","symbol"], observed=True)["closedPnl"]
        .sum().reset_index()
    )
    return (
        result.sort_values("closedPnl", ascending=False)
        .groupby("Classification", observed=True).head(n)
        .reset_index(drop=True)
    )


def compute_asset_sentiment_heatmap(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """
    Pivot: rows = assets (top N by total PnL), cols = sentiment classes,
    values = avg PnL per trade window. Ready for px.imshow().
    """
    if df.empty:
        return pd.DataFrame()
    trades = _aggregate_trades(df)
    top_assets = (
        trades.groupby("symbol", observed=True)["closedPnl"].sum()
        .abs().nlargest(top_n).index
    )
    sub = trades[trades["symbol"].isin(top_assets)]
    pivot = (
        sub.groupby(["symbol","Classification"], observed=True)["closedPnl"]
        .mean().unstack(fill_value=0)
    )
    return pivot


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix between numeric daily metrics."""
    trades  = _aggregate_trades(df)
    daily   = trades.groupby("Date", observed=True).agg(
        daily_pnl    = ("closedPnl","sum"),
        trade_count  = ("closedPnl","count"),
        avg_pnl      = ("closedPnl","mean"),
        avg_leverage = ("leverage","mean") if "leverage" in trades.columns else ("closedPnl","count"),
    ).reset_index()

    # Encode sentiment numerically
    sent_map = {"Extreme Fear":1,"Fear":2,"Neutral":3,"Greed":4,"Extreme Greed":5}
    if "Classification" in df.columns:
        sent_daily = (
            df[["Date","Classification"]].drop_duplicates("Date")
            .assign(sentiment_score=lambda x: x["Classification"].map(sent_map))
        )
        daily = daily.merge(sent_daily[["Date","sentiment_score"]], on="Date", how="left")

    numeric_cols = daily.select_dtypes(include=[np.number]).columns.tolist()
    if "Date" in numeric_cols:
        numeric_cols.remove("Date")
    return daily[numeric_cols].corr(method="pearson")


def compute_day_of_week_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average PnL per (day-of-week, sentiment) cell — for a heatmap.
    """
    if df.empty:
        return pd.DataFrame()
    trades = _aggregate_trades(df)
    trades["day_of_week"] = pd.to_datetime(trades["Date"]).dt.day_name()
    day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    result = (
        trades.groupby(["day_of_week","Classification"], observed=True)["closedPnl"]
        .mean().reset_index()
    )
    result["day_of_week"] = pd.Categorical(result["day_of_week"], categories=day_order, ordered=True)
    return result.sort_values("day_of_week")


def compute_pnl_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Per-classification PnL distribution for box/violin plots."""
    if df.empty:
        return pd.DataFrame()
    trades = _aggregate_trades(df)
    return trades[["Classification","closedPnl"]].copy()


def compute_trader_clusters(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """
    Simple K-means (manual implementation, no sklearn dependency) clustering
    of traders on: total_pnl, win_rate, trade_count, avg_leverage.
    Falls back gracefully if fewer traders than clusters.
    """
    lb = compute_trader_leaderboard(df)
    if lb.empty or len(lb) < n_clusters:
        return lb

    features = ["closedPnl","win_rate","trade_count"]
    if "avg_leverage" in lb.columns:
        features.append("avg_leverage")

    X = lb[features].fillna(0).values.astype(float)

    # Min-max normalise
    mins  = X.min(axis=0)
    maxes = X.max(axis=0)
    rng   = np.where((maxes - mins) == 0, 1, maxes - mins)
    Xn    = (X - mins) / rng

    # K-means (50 iterations, 3 restarts)
    best_labels, best_inertia = None, float("inf")
    rng_state = np.random.default_rng(42)
    for _ in range(3):
        centres = Xn[rng_state.choice(len(Xn), n_clusters, replace=False)]
        labels  = np.zeros(len(Xn), dtype=int)
        for _iter in range(50):
            dists  = np.linalg.norm(Xn[:, None] - centres[None, :], axis=2)
            labels = dists.argmin(axis=1)
            new_c  = np.array([Xn[labels == k].mean(axis=0) if (labels == k).any() else centres[k]
                               for k in range(n_clusters)])
            if np.allclose(new_c, centres):
                break
            centres = new_c
        inertia = sum(np.linalg.norm(Xn[i] - centres[labels[i]])**2 for i in range(len(Xn)))
        if inertia < best_inertia:
            best_inertia, best_labels = inertia, labels.copy()

    lb["cluster"] = best_labels
    cluster_names = {0:"Conservative",1:"Aggressive",2:"Consistent",3:"Speculative"}
    lb["cluster_label"] = lb["cluster"].map(
        lambda c: cluster_names.get(c, f"Cluster {c}")
    )
    return lb


def compute_sentiment_transition_impact(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare PnL on days when sentiment IMPROVES vs DETERIORATES vs STAYS SAME.
    Returns a summary DataFrame.
    """
    sent_num = {"Extreme Fear":1,"Fear":2,"Neutral":3,"Greed":4,"Extreme Greed":5}
    trades   = _aggregate_trades(df)
    daily    = trades.groupby("Date", observed=True).agg(
        daily_pnl=("closedPnl","sum"),
        Classification=("Classification","first")
    ).reset_index().sort_values("Date")

    daily["sent_num"]   = daily["Classification"].map(sent_num)
    daily["sent_delta"] = daily["sent_num"].diff()
    daily["transition"] = daily["sent_delta"].apply(
        lambda d: "Improving" if d > 0 else ("Deteriorating" if d < 0 else "Stable")
        if pd.notna(d) else "Stable"
    )
    return (
        daily.groupby("transition")
        .agg(avg_pnl=("daily_pnl","mean"), total_pnl=("daily_pnl","sum"),
             days=("daily_pnl","count"))
        .reset_index()
    )


def compute_monthly_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly PnL heatmap (year × month)."""
    if df.empty:
        return pd.DataFrame()
    trades = _aggregate_trades(df)
    trades["year"]  = pd.to_datetime(trades["Date"]).dt.year
    trades["month"] = pd.to_datetime(trades["Date"]).dt.month
    pivot = (
        trades.groupby(["year","month"], observed=True)["closedPnl"]
        .sum().unstack(fill_value=0)
    )
    pivot.columns = [f"{m:02d}" for m in pivot.columns]
    return pivot
