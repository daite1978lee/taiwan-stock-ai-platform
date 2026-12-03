"""
擴充特徵（v2）：個股時序 + 橫斷面相對強弱。

由 add_all_features 在合併全池後呼叫，因此可計算跨股票、
跨族群的橫斷面因子。
"""

import numpy as np
import pandas as pd


NEW_FEATURES = [
    # 動能結構
    "Return_5D_vs_20D",
    "Price_Position_60D",
    "MA_Alignment",
    "Slope_MA20_5D",
    # 波動與風險
    "MaxDD_20D",
    "Downside_Vol_20D",
    "BB_Position",
    # 量價與跳空
    "Gap_Ratio",
    "Volume_Return_Corr_20D",
    "Turnover_Value_Ratio",
    # 籌碼（以成交金額標準化）
    "Inst_NetBuy_Value_Ratio",
    # 橫斷面相對強弱
    "Market_Return_5D",
    "Rel_Strength_5D",
    "Rel_Strength_20D",
    "Industry_RS_5D",
]


EXTERNAL_FEATURES = [
    "Revenue_YoY",
    "Revenue_MoM",
    "Revenue_YoY_3M",
    "Revenue_YoY_12M_Trend",
    "Margin_Balance_Change_1D",
    "Margin_Balance_Change_5D",
    "Margin_Balance_Change_20D",
    "Margin_Utilization",
    "Short_Margin_Ratio",
    "Lending_5D_20D_Ratio",
    "Lending_Volume_Ratio",
]


def _rolling_group(grouped_series, window, method):
    """對每個股票分組做 rolling 後回填原索引。"""

    rolling = getattr(
        grouped_series.rolling(window, min_periods=window),
        method,
    )()

    return rolling.reset_index(level=0, drop=True)


def add_extra_features(dataframe):
    """在既有 32 特徵後追加 v2 特徵。"""

    df = dataframe.copy()
    df = df.sort_values(["StockID", "date"]).reset_index(drop=True)

    grouped = df.groupby("StockID", group_keys=False)

    eps = 1e-9

    close = df["Close"]
    volume = df["Volume"]

    # ---------------- 動能結構 ----------------
    df["Return_5D_vs_20D"] = (
        df["Return_5D"] - df["Return_20D"] / 4
    )

    high_60 = _rolling_group(grouped["Close"], 60, "max")
    low_60 = _rolling_group(grouped["Close"], 60, "min")

    df["Price_Position_60D"] = (
        (close - low_60) / (high_60 - low_60 + eps)
    )

    df["MA_Alignment"] = (
        (df["MA5"] > df["MA10"]).astype(float)
        + (df["MA10"] > df["MA20"]).astype(float)
        + (df["MA20"] > df["MA60"]).astype(float)
    )

    ma20_shift = grouped["MA20"].shift(5)
    df["Slope_MA20_5D"] = df["MA20"] / (ma20_shift + eps) - 1

    # ---------------- 波動與風險 ----------------
    rolling_max_20 = _rolling_group(grouped["Close"], 20, "max")
    df["MaxDD_20D"] = close / (rolling_max_20 + eps) - 1

    downside = df["Return_1D"].where(df["Return_1D"] < 0, 0.0)
    downside_sq = downside ** 2
    mean_downside = _rolling_group(
        downside_sq.groupby(df["StockID"]),
        20,
        "mean",
    )
    df["Downside_Vol_20D"] = np.sqrt(mean_downside)

    close_std_20 = _rolling_group(grouped["Close"], 20, "std")
    df["BB_Position"] = (
        2 * (close - df["MA20"]) / (2 * close_std_20 + eps)
    )

    # ---------------- 量價與跳空 ----------------
    prev_close = grouped["Close"].shift(1)
    df["Gap_Ratio"] = df["Open"] / (prev_close + eps) - 1

    volume_series = df["Volume"].astype(float)
    return_series = df["Return_1D"].astype(float)

    corr_values = []
    for _, idx in df.groupby("StockID").groups.items():
        corr = volume_series.loc[idx].rolling(20).corr(
            return_series.loc[idx]
        )
        corr_values.append(corr)

    df["Volume_Return_Corr_20D"] = pd.concat(corr_values).sort_index()

    turnover = (close * volume).replace(0, np.nan)
    turnover_mean_20 = _rolling_group(
        turnover.groupby(df["StockID"]),
        20,
        "mean",
    )
    df["Turnover_Value_Ratio"] = (
        turnover / (turnover_mean_20 + eps)
    ).clip(0, 10)

    df["Inst_NetBuy_Value_Ratio"] = (
        df["Institutional_Total_NetBuy"]
        / (turnover + eps)
    ).clip(-1, 1)

    # ---------------- 橫斷面相對強弱 ----------------
    market_5d = df.groupby("date")["Return_5D"].transform("mean")
    market_20d = df.groupby("date")["Return_20D"].transform("mean")

    df["Market_Return_5D"] = market_5d
    df["Rel_Strength_5D"] = df["Return_5D"] - market_5d
    df["Rel_Strength_20D"] = df["Return_20D"] - market_20d

    industry_5d = df.groupby(
        ["date", "Industry"]
    )["Return_5D"].transform("mean")

    df["Industry_RS_5D"] = industry_5d - market_5d

    df = df.replace([np.inf, -np.inf], np.nan)

    return df.sort_values(
        ["date", "StockID"]
    ).reset_index(drop=True)
