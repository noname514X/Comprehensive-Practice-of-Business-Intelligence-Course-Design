# -*- coding: utf-8 -*-
"""最终特征集的回测复核（口径与交付一致）。

与 backtest.py 的区别：
  * 强制使用最终特征集 FINAL_DAY_FEATS（base + rest_ratio/rest_factor）
  * 不含 cny_offset / is_cny_window / is_cny_peak / is_covid /
    is_rest_day / is_low_day（消融实验结论，见 results/ablation_features.csv）
  * 输出到 results/backtest_metrics_final.csv，不覆盖已有回测结果

复用 backtest.run_backtest 的完整流程，保证与最终预测脚本逻辑一致。
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "src"))
import features as F  # noqa: E402
from backtest import run_backtest  # noqa: E402
from predict import FINAL_DAY_FEATS  # noqa: E402

CUTS = ["2021-04-30", "2021-05-31", "2021-06-30", "2021-07-15",
        "2021-07-31", "2021-08-10", "2021-08-20", "2021-08-25"]


def main():
    df = pd.read_csv(ROOT / "analysis/cache/load.csv", parse_dates=["ts", "date"])
    df = df.sort_values("ts").reset_index(drop=True)
    df = F.decompose(df)

    orig = list(F.DAY_FEATS)
    F.DAY_FEATS[:] = FINAL_DAY_FEATS
    rows, preds = [], []
    for c in CUTS:
        r, p = run_backtest(df, c)
        r["cut"] = c
        rows.append(r)
        preds.append(p)
    F.DAY_FEATS[:] = orig

    res = pd.DataFrame(rows)[["cut", "n", "n_zero", "hit0", "MAE", "RMSE", "MAPE",
                              "sMAPE", "R2", "n_clean", "MAPE_clean", "MAE_clean",
                              "RMSE_clean", "R2_clean"]]
    print()
    print(res.to_string(index=False))
    print("\n最终特征集 8 切点均值: MAPE=%.3f%%  MAE=%.0f  RMSE=%.0f  R2=%.4f" %
          (res["MAPE_clean"].mean(), res["MAE_clean"].mean(),
           res["RMSE_clean"].mean(), res["R2_clean"].mean()))
    res.to_csv(ROOT / "analysis/results/backtest_metrics_final.csv", index=False)
    pd.concat(preds).to_csv(ROOT / "analysis/results/backtest_predictions_final.csv",
                            index=False)
    print("-> analysis/results/backtest_metrics_final.csv")


if __name__ == "__main__":
    main()
