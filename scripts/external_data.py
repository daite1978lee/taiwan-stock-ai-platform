"""
FinMind 外部資料：月營收、融資融券、借券成交。

提供：
  fetch_external_data(stock_ids, full=False)  下載並累積寫入 data/raw_external
  load_external_data(stock_ids)               讀取並彙總成日頻面板
"""

import time
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DIR = PROJECT_ROOT / "data" / "raw_external"

API_URL = "https://api.finmindtrade.com/api/v4/data"
REQUEST_SLEEP = 0.35
FULL_START_DATE = "2020-01-01"

DATASETS = {
    "revenue": "TaiwanStockMonthRevenue",
    "margin": "TaiwanStockMarginPurchaseShortSale",
    "lending": "TaiwanStockSecuritiesLending",
}


class FinMindClient:
    def __init__(self, token):
        self.token = token
        self.session = requests.Session()

    def query(self, dataset, data_id, start_date, retries=3):
        params = {
            "dataset": dataset,
            "data_id": data_id,
            "start_date": start_date,
            "token": self.token,
        }

        for attempt in range(retries):
            try:
                response = self.session.get(
                    API_URL,
                    params=params,
                    timeout=60,
                )
                payload = response.json()
                status = payload.get("status")

                if status == 200:
                    return pd.DataFrame(payload.get("data", []))

                if status == 402:
                    raise RuntimeError(
                        "FinMind 額度不足（402），請稍後或升級方案。"
                    )

                time.sleep(2)

            except (requests.RequestException, ValueError):
                time.sleep(2)

        return pd.DataFrame()


def _paths(dataset_key, stock_id):
    folder = EXTERNAL_DIR / dataset_key
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{stock_id}.parquet"


def fetch_external_data(stock_ids, token, full=False, verbose=True):
    """逐檔下載並與既有檔案合併（去重）。"""

    client = FinMindClient(token)
    today = pd.Timestamp.today().normalize()

    if full:
        start_map = {
            "revenue": "2019-01-01",
            "margin": "2020-01-01",
            "lending": "2020-01-01",
        }
    else:
        start_map = {
            "revenue": (today - pd.Timedelta(days=400)).strftime("%Y-%m-%d"),
            "margin": (today - pd.Timedelta(days=40)).strftime("%Y-%m-%d"),
            "lending": (today - pd.Timedelta(days=40)).strftime("%Y-%m-%d"),
        }

    for number, stock_id in enumerate(stock_ids, start=1):
        if verbose:
            print(f"[{number}/{len(stock_ids)}] {stock_id} 外部資料")

        for key, dataset in DATASETS.items():
            path = _paths(key, stock_id)
            new_df = client.query(
                dataset,
                stock_id,
                start_map[key],
            )
            time.sleep(REQUEST_SLEEP)

            if new_df.empty:
                continue

            new_df["date"] = pd.to_datetime(
                new_df["date"],
                errors="coerce",
            )

            if path.exists():
                old_df = pd.read_parquet(path)
                old_df["date"] = pd.to_datetime(
                    old_df["date"],
                    errors="coerce",
                )
                new_df = pd.concat(
                    [old_df, new_df],
                    ignore_index=True,
                )

            new_df = (
                new_df.dropna(subset=["date"])
                .drop_duplicates()
                .sort_values("date")
                .reset_index(drop=True)
            )
            new_df.to_parquet(path, index=False)


def _load_folder(key, stock_ids):
    frames = []

    for stock_id in stock_ids:
        path = _paths(key, stock_id)
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        frame["StockID"] = stock_id
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def build_revenue_panel(stock_ids):
    """月營收 → 公布日對齊的日頻面板（避免未來資訊）。"""

    revenue = _load_folder("revenue", stock_ids)
    if revenue.empty:
        return pd.DataFrame()

    revenue = revenue.copy()
    revenue["revenue"] = pd.to_numeric(
        revenue["revenue"], errors="coerce"
    )
    revenue["revenue_month"] = pd.to_numeric(
        revenue["revenue_month"], errors="coerce"
    )
    revenue["revenue_year"] = pd.to_numeric(
        revenue["revenue_year"], errors="coerce"
    )

    revenue["period"] = (
        revenue["revenue_year"] * 12 + revenue["revenue_month"]
    )

    revenue = revenue.sort_values(["StockID", "period"])
    grouped = revenue.groupby("StockID", group_keys=False)

    revenue["Revenue_YoY"] = (
        revenue["revenue"]
        / (grouped["revenue"].shift(12) + 1e-9)
        - 1
    )
    revenue["Revenue_MoM"] = (
        revenue["revenue"]
        / (grouped["revenue"].shift(1) + 1e-9)
        - 1
    )
    revenue["Revenue_YoY_3M"] = (
        revenue.groupby("StockID")["Revenue_YoY"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    )
    revenue["Revenue_YoY_12M_Trend"] = (
        revenue["Revenue_YoY"]
        - revenue.groupby("StockID")["Revenue_YoY"].shift(12)
    )

    # 極端值裁切（小基期造成失真）
    revenue["Revenue_YoY"] = revenue["Revenue_YoY"].clip(-1, 5)
    revenue["Revenue_MoM"] = revenue["Revenue_MoM"].clip(-0.9, 5)
    revenue["Revenue_YoY_3M"] = revenue["Revenue_YoY_3M"].clip(-1, 5)
    revenue["Revenue_YoY_12M_Trend"] = (
        revenue["Revenue_YoY_12M_Trend"].clip(-3, 3)
    )

    # 以公告日（create_time）落到日曆，查表時不會用到未公布數字
    revenue["publish_date"] = pd.to_datetime(
        revenue.get("create_time"),
        errors="coerce",
    )
    revenue["publish_date"] = revenue["publish_date"].fillna(
        revenue["date"] + pd.offsets.MonthBegin(1)
    )

    panel = revenue[
        [
            "StockID",
            "publish_date",
            "Revenue_YoY",
            "Revenue_MoM",
            "Revenue_YoY_3M",
            "Revenue_YoY_12M_Trend",
        ]
    ].rename(columns={"publish_date": "date"})

    return (
        panel.dropna(subset=["date"])
        .sort_values(["StockID", "date"])
        .reset_index(drop=True)
    )


def build_margin_panel(stock_ids):
    margin = _load_folder("margin", stock_ids)
    if margin.empty:
        return pd.DataFrame()

    for column in [
        "MarginPurchaseBuy",
        "MarginPurchaseSell",
        "MarginPurchaseCashRepayment",
        "MarginPurchaseTodayBalance",
        "MarginPurchaseYesterdayBalance",
        "MarginPurchaseLimit",
        "ShortSaleTodayBalance",
        "ShortSaleYesterdayBalance",
        "OffsetLoanAndShort",
    ]:
        if column in margin.columns:
            margin[column] = pd.to_numeric(
                margin[column], errors="coerce"
            )

    margin = margin.sort_values(["StockID", "date"])
    grouped = margin.groupby("StockID", group_keys=False)

    balance = margin["MarginPurchaseTodayBalance"]

    margin["Margin_Balance_Change_1D"] = (
        balance / (margin["MarginPurchaseYesterdayBalance"] + 1e-9) - 1
    )
    margin["Margin_Balance_Change_5D"] = (
        balance / (grouped["MarginPurchaseTodayBalance"].shift(5) + 1e-9)
        - 1
    )
    margin["Margin_Balance_Change_20D"] = (
        balance / (grouped["MarginPurchaseTodayBalance"].shift(20) + 1e-9)
        - 1
    )
    margin["Margin_Utilization"] = (
        balance / (margin["MarginPurchaseLimit"] + 1e-9)
    )
    margin["Short_Margin_Ratio"] = (
        margin["ShortSaleTodayBalance"] / (balance + 1e-9)
    ).clip(0, 2)

    # 融資餘額變動裁切，避免極小基期造成爆量
    for column in [
        "Margin_Balance_Change_1D",
        "Margin_Balance_Change_5D",
        "Margin_Balance_Change_20D",
    ]:
        margin[column] = margin[column].clip(-0.9, 1.5)

    return margin[
        [
            "date",
            "StockID",
            "Margin_Balance_Change_1D",
            "Margin_Balance_Change_5D",
            "Margin_Balance_Change_20D",
            "Margin_Utilization",
            "Short_Margin_Ratio",
        ]
    ]


def build_lending_panel(stock_ids, base_df=None):
    lending = _load_folder("lending", stock_ids)
    if lending.empty:
        return pd.DataFrame()

    lending["volume"] = pd.to_numeric(
        lending["volume"], errors="coerce"
    )

    daily = (
        lending
        .groupby(["StockID", "date"])["volume"]
        .sum()
        .reset_index()
        .rename(columns={"volume": "Lending_Volume"})
        .sort_values(["StockID", "date"])
    )

    # 補齊沒有借券成交的交易日（視為 0）
    if base_df is not None and not base_df.empty:
        grids = []

        for stock_id, base_part in base_df.groupby("StockID"):
            stock_daily = daily[daily["StockID"] == stock_id]
            grid = base_part[["StockID", "date"]].copy()
            grid = grid.merge(
                stock_daily,
                on=["StockID", "date"],
                how="left",
            )
            grids.append(grid)

        daily = (
            pd.concat(grids, ignore_index=True)
            .assign(Lending_Volume=lambda d: d["Lending_Volume"].fillna(0.0))
            .sort_values(["StockID", "date"])
        )

    grouped = daily.groupby("StockID", group_keys=False)

    daily["Lending_Volume_5D"] = grouped["Lending_Volume"].transform(
        lambda s: s.rolling(5, min_periods=1).sum()
    )
    daily["Lending_Volume_20D"] = grouped["Lending_Volume"].transform(
        lambda s: s.rolling(20, min_periods=5).sum()
    )
    daily["Lending_5D_20D_Ratio"] = (
        daily["Lending_Volume_5D"]
        / (daily["Lending_Volume_20D"] + 1e-9)
    )
    daily["Lending_Volume_Ratio"] = (
        daily["Lending_Volume"]
        / (grouped["Lending_Volume"].transform(
            lambda s: s.rolling(20, min_periods=5).mean()
        ) + 1e-9)
    ).clip(0, 10)

    return daily[
        [
            "date",
            "StockID",
            "Lending_5D_20D_Ratio",
            "Lending_Volume_Ratio",
        ]
    ]


def load_external_panel(stock_ids):
    """回傳可與日頻價格資料 left join 的外部特徵面板。"""

    revenue = build_revenue_panel(stock_ids)
    margin = build_margin_panel(stock_ids)
    lending = build_lending_panel(stock_ids, base_df=margin)

    if margin.empty:
        return pd.DataFrame()

    panel = margin.copy()

    if not lending.empty:
        panel = panel.merge(
            lending,
            on=["date", "StockID"],
            how="left",
        )

    if not revenue.empty:
        pieces = []

        for stock_id, stock_daily in panel.groupby("StockID"):
            stock_revenue = revenue[
                revenue["StockID"] == stock_id
            ].sort_values("date")

            if stock_revenue.empty:
                pieces.append(stock_daily)
                continue

            merged = pd.merge_asof(
                stock_daily.sort_values("date"),
                stock_revenue.drop(columns=["StockID"]),
                on="date",
                direction="backward",
            )
            pieces.append(merged)

        panel = pd.concat(pieces, ignore_index=True)

    return panel.sort_values(["StockID", "date"]).reset_index(drop=True)
