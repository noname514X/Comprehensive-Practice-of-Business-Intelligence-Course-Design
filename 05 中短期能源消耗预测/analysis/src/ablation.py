# -*- coding: utf-8 -*-
"""特征消融实验：验证各特征组的增量贡献，并检查训练/推理一致性。

每一组配置都跑完整的 8 切点回测，输出清洗后 MAPE。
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

CUTS = ["2021-04-30", "2021-05-31", "2021-06-30", "2021-07-15",
        "2021-07-31", "2021-08-10", "2021-08-20", "2021-08-25"]

BASE_DAY = [
    "L1", "L2", "L3", "L7", "L14", "L28", "L56", "L364",
    "dow_base", "dow_base_adj",
    "dow", "is_holiday", "month", "tmax", "tmin", "tavg",
    "temp_range", "is_rain", "wind_lv_d", "heat_idx", "cold_idx",
    "tavg_dev", "tmax_dev", "tmin_dev",
    "dmax_L1", "dmin_L1", "dmax_L7", "dmin_L7", "dmed_L1",
    "dmean_ma7", "dmean_ma28",
]
GROUPS = {
    "base": [],
    "+cny": ["cny_offset", "is_cny_window", "is_cny_peak"],
    "+covid": ["is_covid"],
    "+rest": ["is_rest_day", "is_low_day"],
    "+rest_ratio": ["rest_ratio", "rest_factor"],
    "+cny+covid+rest": ["cny_offset", "is_cny_window", "is_cny_peak",
                        "is_covid", "is_rest_day", "is_low_day"],
    "all": ["cny_offset", "is_cny_window", "is_cny_peak", "is_covid",
            "is_rest_day", "is_low_day", "rest_ratio", "rest_factor"],
}


def main():
    df = pd.read_csv(ROOT / "analysis/cache/load.csv", parse_dates=["ts", "date"])
    df = df.sort_values("ts").reset_index(drop=True)
    df = F.decompose(df)

    orig = list(F.DAY_FEATS)
    rows = []
    for name, extra in GROUPS.items():
        F.DAY_FEATS[:] = BASE_DAY + extra
        mapes, maes, rmses, r2s = [], [], [], []
        for c in CUTS:
            r, _ = run_backtest(df, c, verbose=False)
            mapes.append(r["MAPE_clean"])
            maes.append(r["MAE_clean"])
            rmses.append(r["RMSE_clean"])
            r2s.append(r["R2_clean"])
        rows.append({
            "配置": name, "特征数": len(F.DAY_FEATS),
            "MAPE均值": np.mean(mapes), "MAPE中位": np.median(mapes),
            "MAPE最大": np.max(mapes),
            "MAE均值": np.mean(maes), "RMSE均值": np.mean(rmses),
            "R2均值": np.mean(r2s),
            **{f"MAPE_{c[5:]}": m for c, m in zip(CUTS, mapes)},
        })
        print(f"完成: {name}")
    F.DAY_FEATS[:] = orig
    out = pd.DataFrame(rows)
    print()
    print(out.to_string(index=False))
    out.to_csv(ROOT / "analysis/results/ablation_features.csv", index=False)


if __name__ == "__main__":
    main()
