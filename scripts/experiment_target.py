"""
Target 定義 A/B：
  absolute：5 日報酬 > 1%
  excess  ：5 日報酬 > 全池當日平均（超額報酬 > 0）

用法：python scripts/experiment_target.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from train_model import (  # noqa: E402
    FEATURE_LIST_PATH,
    backtest_strategy,
    kpis,
    load_feature_data,
    run_time_series_cv,
)


def main():
    columns = joblib.load(FEATURE_LIST_PATH)

    print(f"特徵數：{len(columns)}")

    results = {}

    for tag, mode in [
        ("absolute（5日報酬>1%）", "absolute"),
        ("excess（超額報酬>0）", "excess"),
    ]:
        print("\n" + "=" * 70)
        print("實驗：", tag)
        print("=" * 70)

        feature_df, _ = load_feature_data(target_mode=mode)

        valid = feature_df.dropna(
            subset=columns + ["Target"]
        )
        print(
            f"樣本 {len(valid)}｜"
            f"正例比例 {valid['Target'].mean():.3f}"
        )

        oof_all, fold_rows, cv_df = run_time_series_cv(
            feature_df,
            columns,
        )
        oof = oof_all["XGBoost"]

        backtest_df, trades_df = backtest_strategy(
            oof.drop(columns=["Model"])
        )
        kpi = kpis(backtest_df)

        results[tag] = {
            "oof": oof,
            "cv": cv_df,
            "kpi": kpi,
            "auc": float(cv_df["ROC_AUC"].mean()),
            "backtest": backtest_df,
        }

        print(
            f"\nMean AUC {results[tag]['auc']:.4f}｜"
            f"累積 {kpi['累積報酬']:.2%}｜"
            f"年化 {kpi['年化報酬']:.2%}｜"
            f"Sharpe {kpi['Sharpe_Ratio']:.3f}｜"
            f"MDD {kpi['最大回撤']:.2%}"
        )

    print("\n" + "=" * 70)
    print("比較結果")
    print("=" * 70)

    for tag, item in results.items():
        kpi = item["kpi"]
        print(
            f"{tag:<22} AUC {item['auc']:.4f}｜"
            f"累積 {kpi['累積報酬']:>8.2%}｜"
            f"年化 {kpi['年化報酬']:>7.2%}｜"
            f"Sharpe {kpi['Sharpe_Ratio']:>6.3f}｜"
            f"MDD {kpi['最大回撤']:>7.2%}"
        )


if __name__ == "__main__":
    main()
