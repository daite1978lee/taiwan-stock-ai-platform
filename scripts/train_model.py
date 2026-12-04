"""
重訓台股 AI 五日趨勢模型，並重建 OOF、回測與模型比較結果。

輸出：
  models/multi_stock_xgb_5d.pkl
  models/model_features.pkl
  results/oof_predictions_85_5d.parquet
  results/top5_portfolio_backtest.csv
  results/equal_weight_benchmark.csv
  results/portfolio_kpis.csv
  results/fold_backtest_results.csv
  results/timeseries_cv_results.csv
  results/timeseries_cv_summary.csv
  results/top5_trade_records.parquet
  results/top5_strategy_comparison.csv
  results/stock_selection_distribution.csv
  results/industry_selection_distribution.csv
  results/model_comparison_metrics.csv
  results/model_fold_metrics.csv
  results/model_portfolio_comparison.csv
  results/model_equity_curves.csv
"""

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from external_data import load_external_panel  # noqa: E402
from feature_engineering import add_all_features  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "config" / "stocks_list.csv"
MERGED_DIR = PROJECT_ROOT / "data" / "merged"
MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"

MODEL_PATH = MODEL_DIR / "multi_stock_xgb_5d.pkl"
FEATURE_LIST_PATH = MODEL_DIR / "model_features.pkl"

TARGET_THRESHOLD = 0.01
HOLD_DAYS = 5
TRADING_COST = 0.006
N_SPLITS = 5
GAP = 5
PERIODS_PER_YEAR = 252 / HOLD_DAYS

XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.03,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)


def load_feature_data(target_mode="absolute"):
    """載入設定檔股票、合併特徵並計算五日 Target。"""

    stock_ids = (
        pd.read_csv(CONFIG_PATH, dtype=str)["StockID"]
        .str.zfill(4)
        .tolist()
    )

    frames = []
    missing = []

    for stock_id in stock_ids:
        path = MERGED_DIR / f"{stock_id}_merged.parquet"
        if not path.exists():
            missing.append(stock_id)
            continue
        frames.append(pd.read_parquet(path))

    if missing:
        raise FileNotFoundError(f"缺少合併資料：{missing}")

    raw_df = pd.concat(frames, ignore_index=True)
    raw_df["date"] = pd.to_datetime(raw_df["date"])
    raw_df["StockID"] = raw_df["StockID"].astype(str).str.zfill(4)

    external_df = load_external_panel(stock_ids)

    if not external_df.empty:
        external_df["date"] = pd.to_datetime(external_df["date"])
        raw_df = raw_df.merge(
            external_df,
            on=["date", "StockID"],
            how="left",
        )
        print(
            f"外部特徵已併入：{len(external_df.columns) - 2} 欄"
        )

    feature_df = add_all_features(raw_df)

    feature_df["future_return_5d"] = (
        feature_df.groupby("StockID")["Close"].shift(-HOLD_DAYS)
        / feature_df["Close"]
        - 1
    )

    feature_df["market_return_5d"] = (
        feature_df.groupby("date")["future_return_5d"]
        .transform("mean")
    )
    feature_df["excess_return_5d"] = (
        feature_df["future_return_5d"]
        - feature_df["market_return_5d"]
    )

    if target_mode == "excess":
        # 5 日報酬優於全池平均即為 1
        feature_df["Target"] = np.where(
            feature_df["excess_return_5d"] > 0,
            1,
            0,
        )
    else:
        feature_df["Target"] = np.where(
            feature_df["future_return_5d"] > TARGET_THRESHOLD,
            1,
            0,
        )

    feature_df.loc[
        feature_df["future_return_5d"].isna(),
        "Target",
    ] = np.nan

    feature_df = feature_df.sort_values(
        ["date", "StockID"]
    ).reset_index(drop=True)

    return feature_df, stock_ids


def build_models():
    """建立三種比較模型（每次呼叫都回傳全新實例）。"""

    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        "XGBoost": xgb.XGBClassifier(**XGB_PARAMS),
    }


def evaluate(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "Positive_Prediction_Rate": float(np.mean(y_pred)),
    }


def run_time_series_cv(feature_df, feature_columns):
    """依 unique 交易日期做 TimeSeriesSplit，產生 OOF 預測。"""

    valid_df = feature_df.dropna(
        subset=feature_columns + ["Target"]
    ).reset_index(drop=True)

    dates = np.array(
        sorted(valid_df["date"].unique())
    )

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS,
        gap=GAP,
    )

    models = build_models()
    oof_parts = {name: [] for name in models}
    fold_rows = {name: [] for name in models}
    cv_rows = []

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(dates),
        start=1,
    ):
        train_dates = dates[train_idx]
        valid_dates = dates[valid_idx]

        train_df = valid_df[
            valid_df["date"].isin(train_dates)
        ]
        valid_part = valid_df[
            valid_df["date"].isin(valid_dates)
        ]

        x_train = train_df[feature_columns]
        y_train = train_df["Target"].astype(int)
        x_valid = valid_part[feature_columns]
        y_valid = valid_part["Target"].astype(int)

        print(
            f"\nFold {fold}: "
            f"train {len(train_df)} 筆 "
            f"({train_dates.min():%Y-%m-%d}~{train_dates.max():%Y-%m-%d}) "
            f"valid {len(valid_part)} 筆 "
            f"({valid_dates.min():%Y-%m-%d}~{valid_dates.max():%Y-%m-%d})"
        )

        for name, model in models.items():
            started = time.time()
            model.fit(x_train, y_train)
            seconds = time.time() - started

            prob = model.predict_proba(x_valid)[:, 1]
            metrics = evaluate(y_valid, prob)

            fold_rows[name].append(
                {
                    "Model": name,
                    "Fold": fold,
                    **metrics,
                    "Train_Start": pd.Timestamp(train_dates.min()),
                    "Train_End": pd.Timestamp(train_dates.max()),
                    "Valid_Start": pd.Timestamp(valid_dates.min()),
                    "Valid_End": pd.Timestamp(valid_dates.max()),
                    "Train_Dates": len(train_dates),
                    "Valid_Dates": len(valid_dates),
                    "Train_Rows": len(train_df),
                    "Valid_Rows": len(valid_part),
                    "Negative_Count": int((y_valid == 0).sum()),
                    "Positive_Count": int((y_valid == 1).sum()),
                    "Scale_Pos_Weight": float(
                        (y_train == 0).sum()
                        / max((y_train == 1).sum(), 1)
                    ),
                    "Seconds": seconds,
                }
            )

            part = valid_part[
                [
                    "date",
                    "StockID",
                    "StockName",
                    "Industry",
                    "Close",
                    "future_return_5d",
                    "Target",
                ]
            ].copy()
            part["Predicted_Probability"] = prob
            part["Predicted_Class_050"] = (prob >= 0.5).astype(int)
            part["Fold"] = fold
            part["Model"] = name
            oof_parts[name].append(part)

            if name == "XGBoost":
                cv_rows.append(
                    {
                        "Fold": fold,
                        "TrainStart": pd.Timestamp(train_dates.min()),
                        "TrainEnd": pd.Timestamp(train_dates.max()),
                        "ValidStart": pd.Timestamp(valid_dates.min()),
                        "ValidEnd": pd.Timestamp(valid_dates.max()),
                        "TrainSamples": len(train_df),
                        "ValidSamples": len(valid_part),
                        "TrainPositiveRate": float(y_train.mean()),
                        "ValidPositiveRate": float(y_valid.mean()),
                        **metrics,
                    }
                )

            print(
                f"  {name:<20} AUC {metrics['ROC_AUC']:.4f} "
                f"Acc {metrics['Accuracy']:.4f} "
                f"({seconds:.1f}s)"
            )

    oof = {
        name: pd.concat(parts, ignore_index=True)
        for name, parts in oof_parts.items()
    }

    return oof, fold_rows, pd.DataFrame(cv_rows)


def backtest_strategy(oof_df, top_n=5):
    """每五個交易日以機率取前 N 名等權持有一期。"""

    working = oof_df.sort_values(
        ["date", "Predicted_Probability"],
        ascending=[True, False],
    )

    dates = np.array(sorted(working["date"].unique()))
    rebalance_dates = dates[::HOLD_DAYS]

    rows = []
    trades = []

    for date in rebalance_dates:
        day_df = working[working["date"] == date]
        day_df = day_df.assign(
            Probability_Rank=day_df["Predicted_Probability"].rank(
                ascending=False,
                method="first",
            )
        )
        day_df = day_df.assign(
            Probability_Group=pd.qcut(
                day_df["Predicted_Probability"].rank(method="first"),
                5,
                labels=[
                    "最低20%",
                    "偏低20%",
                    "中間20%",
                    "偏高20%",
                    "最高20%",
                ],
            )
        )

        top_df = day_df.nsmallest(top_n, "Probability_Rank")

        if top_df.empty:
            continue

        gross = float(top_df["future_return_5d"].mean())
        net = gross - TRADING_COST

        rows.append(
            {
                "date": date,
                "Portfolio_Gross_Return": gross,
                "Portfolio_Net_Return": net,
                "Target_Hit_Rate": float(top_df["Target"].mean()),
                "Average_AI_Score": float(
                    top_df["Predicted_Probability"].mean()
                ),
                "Stock_Count": len(top_df),
            }
        )

        for record in top_df.itertuples():
            trades.append(
                {
                    "date": record.date,
                    "StockID": record.StockID,
                    "StockName": record.StockName,
                    "Industry": record.Industry,
                    "Close": record.Close,
                    "future_return_5d": record.future_return_5d,
                    "Target": record.Target,
                    "Predicted_Probability": record.Predicted_Probability,
                    "Predicted_Class_050": record.Predicted_Class_050,
                    "Fold": record.Fold,
                    "Probability_Rank": record.Probability_Rank,
                    "Probability_Group": str(record.Probability_Group),
                    "Net_Return": record.future_return_5d - TRADING_COST,
                }
            )

    backtest_df = pd.DataFrame(rows)
    backtest_df = add_equity(backtest_df)

    return backtest_df, pd.DataFrame(trades)


def backtest_benchmark(oof_df):
    """同期間可用股票等權基準。"""

    working = oof_df

    dates = np.array(sorted(working["date"].unique()))
    rebalance_dates = dates[::HOLD_DAYS]

    rows = []

    for date in rebalance_dates:
        day_df = working[working["date"] == date]

        if day_df.empty:
            continue

        gross = float(day_df["future_return_5d"].mean())

        rows.append(
            {
                "date": date,
                "Portfolio_Gross_Return": gross,
                "Portfolio_Net_Return": gross - TRADING_COST,
                "Target_Hit_Rate": float(day_df["Target"].mean()),
                "Stock_Count": len(day_df),
            }
        )

    return add_equity(pd.DataFrame(rows))


def add_equity(backtest_df):
    backtest_df = backtest_df.copy()
    backtest_df["Gross_Equity"] = (
        1 + backtest_df["Portfolio_Gross_Return"]
    ).cumprod()
    backtest_df["Net_Equity"] = (
        1 + backtest_df["Portfolio_Net_Return"]
    ).cumprod()
    backtest_df["Running_Max"] = backtest_df["Net_Equity"].cummax()
    backtest_df["Drawdown"] = (
        backtest_df["Net_Equity"] / backtest_df["Running_Max"] - 1
    )
    return backtest_df


def kpis(backtest_df):
    """計算策略與基準的績效指標。"""

    returns = backtest_df["Portfolio_Net_Return"]
    equity = float(backtest_df["Net_Equity"].iloc[-1])
    periods = len(backtest_df)

    cumulative = equity - 1
    annual_return = equity ** (PERIODS_PER_YEAR / periods) - 1
    annual_vol = float(returns.std(ddof=1)) * np.sqrt(PERIODS_PER_YEAR)

    return {
        "回測期數": periods,
        "累積報酬": cumulative,
        "年化報酬": annual_return,
        "年化波動率": annual_vol,
        "最大回撤": float(backtest_df["Drawdown"].min()),
        "Sharpe_Ratio": (
            float(returns.mean()) * PERIODS_PER_YEAR / annual_vol
            if annual_vol > 0
            else 0.0
        ),
        "每期勝率": float((returns > 0).mean()),
        "每期虧損率": float((returns <= 0).mean()),
        "平均每期成本後報酬": float(returns.mean()),
        "每期報酬中位數": float(returns.median()),
        "最佳一期": float(returns.max()),
        "最差一期": float(returns.min()),
    }


def build_fold_backtest(oof_df, fold_count):
    rows = []

    for fold in range(1, fold_count + 1):
        fold_oof = oof_df[oof_df["Fold"] == fold]

        if fold_oof.empty:
            continue

        top5_df, _ = backtest_strategy(fold_oof)
        bench_df = backtest_benchmark(fold_oof)

        top_kpi = kpis(top5_df)
        bench_kpi = kpis(bench_df)

        rows.append(
            {
                "Fold": fold,
                "Start_Date": top5_df["date"].min(),
                "End_Date": top5_df["date"].max(),
                "Periods": len(top5_df),
                "Top5_Total_Return": top_kpi["累積報酬"],
                "Benchmark_Total_Return": bench_kpi["累積報酬"],
                "Top5_Average_Return": top_kpi["平均每期成本後報酬"],
                "Benchmark_Average_Return": bench_kpi["平均每期成本後報酬"],
                "Average_Excess_Return": (
                    top_kpi["平均每期成本後報酬"]
                    - bench_kpi["平均每期成本後報酬"]
                ),
                "Top5_Win_Rate": top_kpi["每期勝率"],
                "Benchmark_Win_Rate": bench_kpi["每期勝率"],
                "Top5_Max_Drawdown": top_kpi["最大回撤"],
                "Benchmark_Max_Drawdown": bench_kpi["最大回撤"],
                "Top5_Sharpe": top_kpi["Sharpe_Ratio"],
                "Benchmark_Sharpe": bench_kpi["Sharpe_Ratio"],
            }
        )

    return pd.DataFrame(rows)


def build_selection_tables(trades_df):
    stock_rows = []
    total = len(trades_df)

    for (stock_id, name, industry), group in trades_df.groupby(
        ["StockID", "StockName", "Industry"]
    ):
        stock_rows.append(
            {
                "StockID": stock_id,
                "StockName": name,
                "Industry": industry,
                "被選次數": len(group),
                "平均AI分數": float(group["Predicted_Probability"].mean()),
                "平均未來5日報酬": float(group["future_return_5d"].mean()),
                "成本後平均報酬": float(group["Net_Return"].mean()),
                "達標率": float((group["Target"] == 1).mean()),
                "選取占比": len(group) / total if total else 0.0,
            }
        )

    stock_df = pd.DataFrame(stock_rows).sort_values(
        "被選次數", ascending=False
    )

    date_count = trades_df["date"].nunique()

    industry_rows = []

    for industry, group in trades_df.groupby("Industry"):
        industry_rows.append(
            {
                "Industry": industry,
                "被選次數": len(group),
                "選股日期數": group["date"].nunique(),
                "平均AI分數": float(group["Predicted_Probability"].mean()),
                "成本後平均報酬": float(group["Net_Return"].mean()),
                "選取占比": len(group) / total if total else 0.0,
            }
        )

    industry_df = pd.DataFrame(industry_rows).sort_values(
        "被選次數", ascending=False
    )

    return stock_df, industry_df, date_count


def build_strategy_comparison(trades_df, oof_df, date_count):
    benchmark_returns = (
        oof_df.groupby("date")["future_return_5d"].mean()
    )
    benchmark_dates = sorted(oof_df["date"].unique())[::HOLD_DAYS]
    benchmark_returns = benchmark_returns.loc[benchmark_dates]

    return pd.DataFrame(
        [
            {
                "策略": "AI Top 5",
                "樣本數": len(trades_df),
                "選股日期數": date_count,
                "實際達標率": float((trades_df["Target"] == 1).mean()),
                "平均毛報酬": float(trades_df["future_return_5d"].mean()),
                "毛報酬中位數": float(
                    trades_df["future_return_5d"].median()
                ),
                "平均成本後報酬": float(trades_df["Net_Return"].mean()),
                "成本後正報酬率": float(
                    (trades_df["Net_Return"] > 0).mean()
                ),
            },
            {
                "策略": "可用股票等權基準",
                "樣本數": int(len(oof_df)),
                "選股日期數": date_count,
                "實際達標率": float((oof_df["Target"] == 1).mean()),
                "平均毛報酬": float(oof_df["future_return_5d"].mean()),
                "毛報酬中位數": float(
                    oof_df["future_return_5d"].median()
                ),
                "平均成本後報酬": float(
                    benchmark_returns.mean() - TRADING_COST
                ),
                "成本後正報酬率": float(
                    (benchmark_returns - TRADING_COST > 0).mean()
                ),
            },
        ]
    )


def main():
    RESULT_DIR.mkdir(exist_ok=True)

    feature_columns = joblib.load(FEATURE_LIST_PATH)

    feature_df, stock_ids = load_feature_data(target_mode="excess")

    print(
        f"資料載入完成：{len(stock_ids)} 檔、"
        f"{feature_df['date'].nunique()} 個交易日、"
        f"{len(feature_df)} 筆"
    )

    oof_all, fold_rows, cv_df = run_time_series_cv(
        feature_df,
        feature_columns,
    )

    oof_xgb = oof_all["XGBoost"].drop(columns=["Model"])

    # ---------------- 主模型存檔 ----------------
    final_model = xgb.XGBClassifier(**XGB_PARAMS)

    train_df = feature_df.dropna(
        subset=feature_columns + ["Target"]
    )
    final_model.fit(
        train_df[feature_columns],
        train_df["Target"].astype(int),
    )

    joblib.dump(final_model, MODEL_PATH)
    joblib.dump(feature_columns, FEATURE_LIST_PATH)
    pd.DataFrame({"Feature": feature_columns}).to_csv(
        RESULT_DIR / "model_features_32.csv",
        index=False,
    )

    # ---------------- OOF ----------------
    oof_xgb.to_parquet(
        RESULT_DIR / "oof_predictions_85_5d.parquet",
        index=False,
    )

    # ---------------- Top5 回測 ----------------
    top5_df, trades_df = backtest_strategy(oof_xgb)
    bench_df = backtest_benchmark(oof_xgb)

    top5_df.to_csv(
        RESULT_DIR / "top5_portfolio_backtest.csv",
        index=False,
    )
    bench_df.to_csv(
        RESULT_DIR / "equal_weight_benchmark.csv",
        index=False,
    )
    trades_df.to_parquet(
        RESULT_DIR / "top5_trade_records.parquet",
        index=False,
    )

    top5_kpi = kpis(top5_df)
    bench_kpi = kpis(bench_df)

    pd.DataFrame(
        [
            {"策略": "AI Top 5", **top5_kpi},
            {"策略": "可用股票等權基準", **bench_kpi},
        ]
    ).to_csv(
        RESULT_DIR / "portfolio_kpis.csv",
        index=False,
    )

    build_fold_backtest(oof_xgb, N_SPLITS).to_csv(
        RESULT_DIR / "fold_backtest_results.csv",
        index=False,
    )

    cv_df.to_csv(
        RESULT_DIR / "timeseries_cv_results.csv",
        index=False,
    )

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC",
    ]
    summary_rows = []
    for column in metric_columns:
        summary_rows.append(
            {
                "Unnamed: 0": column,
                "平均值": float(cv_df[column].mean()),
                "標準差": float(cv_df[column].std(ddof=1)),
                "最低值": float(cv_df[column].min()),
                "最高值": float(cv_df[column].max()),
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        RESULT_DIR / "timeseries_cv_summary.csv",
        index=False,
    )

    # ---------------- 三模型比較 ----------------
    comparison_rows = []
    equity_frames = []
    portfolio_rows = []

    for name, oof_df in oof_all.items():
        fold_metrics = pd.DataFrame(fold_rows[name])
        comparison_rows.append(
            {
                "Model": name,
                "Mean_ROC_AUC": float(fold_metrics["ROC_AUC"].mean()),
                "Std_ROC_AUC": float(fold_metrics["ROC_AUC"].std(ddof=1)),
                "Min_ROC_AUC": float(fold_metrics["ROC_AUC"].min()),
                "Max_ROC_AUC": float(fold_metrics["ROC_AUC"].max()),
                "Overall_OOF_ROC_AUC": roc_auc_score(
                    oof_df["Target"].astype(int),
                    oof_df["Predicted_Probability"],
                ),
                "Accuracy": accuracy_score(
                    oof_df["Target"].astype(int),
                    oof_df["Predicted_Class_050"],
                ),
                "Precision": precision_score(
                    oof_df["Target"].astype(int),
                    oof_df["Predicted_Class_050"],
                    zero_division=0,
                ),
                "Recall": recall_score(
                    oof_df["Target"].astype(int),
                    oof_df["Predicted_Class_050"],
                    zero_division=0,
                ),
                "F1": f1_score(
                    oof_df["Target"].astype(int),
                    oof_df["Predicted_Class_050"],
                    zero_division=0,
                ),
                "Positive_Prediction_Rate": float(
                    oof_df["Predicted_Class_050"].mean()
                ),
                "Sample_Count": len(oof_df),
                "Mean_Training_Seconds": float(
                    fold_metrics["Seconds"].mean()
                ),
                "Total_Training_Seconds": float(
                    fold_metrics["Seconds"].sum()
                ),
            }
        )

        model_bt, _ = backtest_strategy(
            oof_df.drop(columns=["Model"])
        )
        model_kpi = kpis(model_bt)

        portfolio_rows.append(
            {
                "Model": name,
                "Backtest_Periods": model_kpi["回測期數"],
                "Cumulative_Return": model_kpi["累積報酬"],
                "Annual_Return": model_kpi["年化報酬"],
                "Annual_Volatility": model_kpi["年化波動率"],
                "Sharpe_Ratio": model_kpi["Sharpe_Ratio"],
                "Max_Drawdown": model_kpi["最大回撤"],
                "Win_Rate": model_kpi["每期勝率"],
                "Loss_Rate": model_kpi["每期虧損率"],
                "Mean_Gross_Return": float(
                    model_bt["Portfolio_Gross_Return"].mean()
                ),
                "Mean_Net_Return": model_kpi["平均每期成本後報酬"],
                "Median_Net_Return": model_kpi["每期報酬中位數"],
            }
        )

        for fold in range(1, N_SPLITS + 1):
            fold_oof = oof_df[
                (oof_df["Fold"] == fold)
            ].drop(columns=["Model"])

            if fold_oof.empty:
                continue

            fold_bt, _ = backtest_strategy(fold_oof)
            fold_bt = fold_bt.assign(Model=name, Fold=fold)

            equity_frames.append(
                fold_bt[
                    [
                        "date",
                        "Model",
                        "Fold",
                        "Stock_Count",
                        "Portfolio_Gross_Return",
                        "Portfolio_Net_Return",
                        "Average_AI_Score",
                        "Net_Equity",
                        "Running_Max",
                        "Drawdown",
                    ]
                ].rename(
                    columns={
                        "Portfolio_Gross_Return": "Gross_Return",
                        "Portfolio_Net_Return": "Net_Return",
                        "Average_AI_Score": "Mean_Probability",
                        "Running_Max": "Running_Max_Equity",
                    }
                )
            )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        "Mean_ROC_AUC", ascending=False
    )
    comparison_df["ROC_AUC_Rank"] = range(1, len(comparison_df) + 1)
    comparison_df.to_csv(
        RESULT_DIR / "model_comparison_metrics.csv",
        index=False,
    )

    pd.DataFrame(portfolio_rows).to_csv(
        RESULT_DIR / "model_portfolio_comparison.csv",
        index=False,
    )

    model_fold_df = pd.concat(
        [
            pd.DataFrame(rows)
            for rows in fold_rows.values()
        ],
        ignore_index=True,
    )
    model_fold_df.to_csv(
        RESULT_DIR / "model_fold_metrics.csv",
        index=False,
    )

    equity_df = pd.concat(equity_frames, ignore_index=True)
    equity_df["Trading_Cost"] = np.where(
        equity_df["Gross_Return"].notna(),
        TRADING_COST,
        np.nan,
    )
    equity_df = equity_df[
        [
            "date",
            "Model",
            "Fold",
            "Stock_Count",
            "Gross_Return",
            "Trading_Cost",
            "Net_Return",
            "Mean_Probability",
            "Net_Equity",
            "Running_Max_Equity",
            "Drawdown",
        ]
    ]
    equity_df.to_csv(
        RESULT_DIR / "model_equity_curves.csv",
        index=False,
    )

    # ---------------- 選股分布 ----------------
    stock_dist, industry_dist, date_count = build_selection_tables(
        trades_df
    )
    stock_dist.to_csv(
        RESULT_DIR / "stock_selection_distribution.csv",
        index=False,
    )
    industry_dist.to_csv(
        RESULT_DIR / "industry_selection_distribution.csv",
        index=False,
    )

    build_strategy_comparison(
        trades_df,
        oof_xgb,
        date_count,
    ).to_csv(
        RESULT_DIR / "top5_strategy_comparison.csv",
        index=False,
    )

    # ---------------- 結果摘要 ----------------
    print("\n" + "=" * 70)
    print("重訓完成")
    print(f"OOF 樣本數：{len(oof_xgb)}")
    print(
        f"AI Top 5 累積報酬：{top5_kpi['累積報酬']:.4%}"
        f"｜年化 {top5_kpi['年化報酬']:.2%}"
        f"｜Sharpe {top5_kpi['Sharpe_Ratio']:.3f}"
        f"｜最大回撤 {top5_kpi['最大回撤']:.2%}"
    )
    print(
        f"等權基準累積報酬：{bench_kpi['累積報酬']:.4%}"
        f"｜年化 {bench_kpi['年化報酬']:.2%}"
    )
    print(
        "最佳模型（Mean ROC_AUC）：",
        comparison_df.iloc[0]["Model"],
        f"{comparison_df.iloc[0]['Mean_ROC_AUC']:.4f}",
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
