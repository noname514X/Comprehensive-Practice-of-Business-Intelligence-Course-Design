# -*- coding: utf-8 -*-
"""基准模型对比（同一窗口、同一口径）：Persistence / Seasonal / 同槽位中位数 / 本模型。

窗口与 backtest.benchmark 保持一致：2021-08-22 ~ 2021-08-31，
训练截止 2021-08-21（回测切点），10 天 15 分钟粒度。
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
from model import metrics  # noqa: E402
from backtest import run_backtest  # noqa: E402
from predict import FINAL_DAY_FEATS  # noqa: E402

CUT = "2021-08-22"
HORIZON = 10


def main():
    df = pd.read_csv(ROOT / "analysis/cache/load.csv", parse_dates=["ts", "date"])
    df = df.sort_values("ts").reset_index(drop=True)
    df = F.decompose(df)

    start = pd.Timestamp(CUT)
    truth_df = df[(df.ts >= start) & (df.ts < start + pd.Timedelta(days=HORIZON))]
    truth = truth_df["y"].to_numpy(dtype=float)
    s = df.set_index("ts")["y_base"]
    ts = truth_df["ts"]

    n1 = s.reindex(ts - pd.Timedelta(days=1)).to_numpy(dtype=float)
    n7 = s.reindex(ts - pd.Timedelta(days=7)).to_numpy(dtype=float)
    nmed = np.array([
        (s.reindex(pd.date_range(t - pd.Timedelta(days=7), t - pd.Timedelta(days=1),
                                freq="15min")).dropna().median()
         if len(s.reindex(pd.date_range(t - pd.Timedelta(days=7),
                                        t - pd.Timedelta(days=1),
                                        freq="15min")).dropna()) else np.nan)
        for t in ts])

    rows = []
    for name, p in [("Persistence-1d", n1), ("Seasonal-7d", n7),
                    ("近7天同槽位中位数", nmed)]:
        m = metrics(truth, p)
        rows.append({"模型": name, "MAPE": m["MAPE"], "MAE": m["MAE"],
                     "RMSE": m["RMSE"], "R2": m.get("R2", np.nan), "n": m["n"]})

    orig = list(F.DAY_FEATS)
    F.DAY_FEATS[:] = FINAL_DAY_FEATS
    r, _ = run_backtest(df, CUT, horizon=HORIZON, verbose=False)
    F.DAY_FEATS[:] = orig
    rows.append({"模型": "本项目模型（level-shape 分解）", "MAPE": r["MAPE"],
                 "MAE": r["MAE"], "RMSE": r["RMSE"], "R2": r["R2"], "n": r["n"]})

    out = pd.DataFrame(rows).sort_values("MAPE").round(4)
    out.to_csv(ROOT / "analysis/results/benchmark_models.csv", index=False,
               encoding="utf-8-sig")
    print(f"=== 基准对比：{CUT} ~ {start + pd.Timedelta(days=HORIZON - 1)} "
          f"（训练截止 {start - pd.Timedelta(days=1)}）===")
    print(out.to_string(index=False))
    print("-> analysis/results/benchmark_models.csv")


if __name__ == "__main__":
    main()
