"""調倉頻率（horizon）與持倉檔數（top_n）參數掃描。

不改動生產代碼：透過 monkeypatch train_model.HOLD_DAYS 讓
load_feature_data（shift 天數）與 backtest_strategy（調倉步長）
共用同一個 horizon；報酬列名固定為 future_return_5d 以復用回測函式。
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import train_model as tm  # noqa: E402

FEATURE_COLUMNS = joblib.load(tm.FEATURE_LIST_PATH)


def run_one(horizon, top_n):
    """以指定持有天數與持倉檔數訓練並回測，回傳 KPI。"""

    # 同一次掃描內復用同一份特徵資料（只重算 Target 的 shift 天數）
    # 但 horizon 不同時 shift 天數不同，需各自 load。
    tm.HOLD_DAYS = horizon
    tm.PERIODS_PER_YEAR = 252 / horizon

    feature_df, stock_ids = tm.load_feature_data(target_mode="excess")

    oof_all, _, cv_df = tm.run_time_series_cv(
        feature_df,
        FEATURE_COLUMNS,
    )
    oof_xgb = oof_all["XGBoost"].drop(columns=["Model"])

    backtest_df, _ = tm.backtest_strategy(oof_xgb, top_n=top_n)
    kpi = tm.kpis(backtest_df)

    return {
        "horizon": horizon,
        "top_n": top_n,
        "auc": float(cv_df["ROC_AUC"].mean()),
        "期數": len(backtest_df),
        "累積報酬": kpi["累積報酬"],
        "年化報酬": kpi["年化報酬"],
        "Sharpe_Ratio": kpi["Sharpe_Ratio"],
        "最大回撤": kpi["最大回撤"],
        "每期淨報酬": kpi["平均每期成本後報酬"],
        "勝率": kpi["每期勝率"],
    }


def main():
    print("=" * 72)
    print("參數掃描：調倉頻率 × 持倉檔數（XGBoost，excess 目標）")
    print("=" * 72)

    results = []
    for horizon in [5, 10, 15]:
        for top_n in [3, 5]:
            print(f"\n>>> horizon={horizon} 日　top_n={top_n}")
            r = run_one(horizon, top_n)
            results.append(r)
            print(
                f"    AUC {r['auc']:.4f}｜期數 {r['期數']:>3}｜"
                f"累積 {r['累積報酬']:>8.2%}｜年化 {r['年化報酬']:>7.2%}｜"
                f"Sharpe {r['Sharpe_Ratio']:.3f}｜MDD {r['最大回撤']:>7.2%}"
            )

    df = pd.DataFrame(results)

    print("\n" + "=" * 72)
    print("彙總對比")
    print("=" * 72)
    cols = [
        "horizon", "top_n", "auc", "期數",
        "累積報酬", "年化報酬", "Sharpe_Ratio", "最大回撤",
        "每期淨報酬", "勝率",
    ]
    summary = df[cols].copy()
    for c in ["auc", "累積報酬", "年化報酬", "Sharpe_Ratio",
              "最大回撤", "每期淨報酬", "勝率"]:
        summary[c] = summary[c].round(4)
    print(summary.to_string(index=False))

    out = PROJECT_ROOT / "results" / "param_scan.csv"
    summary.to_csv(out, index=False)
    print(f"\n已存：{out}")


if __name__ == "__main__":
    main()
