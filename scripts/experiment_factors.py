"""
特徵 A/B 實驗：既有 32 特徵 vs 加入 v2 因子後。

用法：
    python scripts/experiment_factors.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from extra_features import NEW_FEATURES  # noqa: E402
from train_model import (  # noqa: E402
    FEATURE_LIST_PATH,
    backtest_strategy,
    kpis,
    load_feature_data,
    run_time_series_cv,
)


def summarize(tag, oof_df):
    backtest_df, trades_df = backtest_strategy(oof_df)
    result = kpis(backtest_df)

    print(
        f"{tag}: 特徵 {len(oof_df.columns)} 欄位無關；"
        f"期數 {result['回測期數']}｜"
        f"累積 {result['累積報酬']:.2%}｜"
        f"年化 {result['年化報酬']:.2%}｜"
        f"Sharpe {result['Sharpe_Ratio']:.3f}｜"
        f"MDD {result['最大回撤']:.2%}｜"
        f"每期 {result['平均每期成本後報酬']:.4%}"
    )

    return result, backtest_df, trades_df


def main():
    base_features = joblib.load(FEATURE_LIST_PATH)

    feature_df, _ = load_feature_data()

    print(
        f"資料：{feature_df['date'].nunique()} 交易日、"
        f"{len(feature_df)} 筆"
    )

    experiments = {
        "v1 (32 特徵)": base_features,
        "v2 (32+15 特徵)": base_features + NEW_FEATURES,
    }

    results = {}

    for tag, columns in experiments.items():
        print("\n" + "=" * 70)
        print("實驗：", tag, f"（{len(columns)} 個特徵）")
        print("=" * 70)

        oof_all, fold_rows, cv_df = run_time_series_cv(
            feature_df,
            columns,
        )

        oof = oof_all["XGBoost"]

        auc = float(cv_df["ROC_AUC"].mean())
        acc = float(cv_df["Accuracy"].mean())

        result, backtest_df, trades_df = summarize(tag, oof.drop(columns=["Model"]))

        results[tag] = {
            "features": columns,
            "oof": oof,
            "cv": cv_df,
            "fold_rows": fold_rows,
            "mean_auc": auc,
            "mean_acc": acc,
            "kpi": result,
            "backtest": backtest_df,
            "trades": trades_df,
        }

        print(f"Mean ROC_AUC {auc:.4f}｜Accuracy {acc:.4f}")

    print("\n" + "=" * 70)
    print("比較結果")
    print("=" * 70)

    for tag, item in results.items():
        kpi = item["kpi"]
        print(
            f"{tag:<16} AUC {item['mean_auc']:.4f}｜"
            f"累積 {kpi['累積報酬']:>8.2%}｜"
            f"Sharpe {kpi['Sharpe_Ratio']:>6.3f}｜"
            f"MDD {kpi['最大回撤']:>7.2%}"
        )

    best_tag = max(
        results,
        key=lambda t: (
            results[t]["kpi"]["Sharpe_Ratio"],
            results[t]["kpi"]["累積報酬"],
        ),
    )

    print("\n以 Sharpe 與累積報酬綜合判斷，較佳者：", best_tag)


if __name__ == "__main__":
    main()
