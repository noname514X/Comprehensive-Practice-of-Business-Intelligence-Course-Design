# -*- coding: utf-8 -*-
"""最终预测：用消融选定的最终特征集训练全量模型，输出未来 10 天结果。

最终特征集（依据 analysis/results/ablation_features.csv 的消融结论）：
    base + rest_ratio/rest_factor   -> 清洗后 MAPE 均值 3.30%，R² 0.869（最优）
    不含 cny_offset / is_cny_window / is_cny_peak（春节效应，消融显示无增益）
    不含 is_covid（疫情管控期，消融显示反而变差）
    不含 is_rest_day / is_low_day（单独的 0/1 标记，消融显示不如连续折减比）

输出：
    analysis/results/forecast_10d.csv   未来 10 天 15 分钟粒度预测
    analysis/results/daily_extremes.csv 未来 10 天每日最大/最小负荷及出现时刻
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
from config import SEED  # noqa: E402
import features as F  # noqa: E402
import calendar_map  # noqa: E402
from model import LoadForecaster, ExtremumForecaster  # noqa: E402
from backtest import make_future_daily  # noqa: E402

RESULT_DIR = ROOT / "analysis" / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 最终特征集
FINAL_DAY_FEATS = [
    "L1", "L2", "L3", "L7", "L14", "L28", "L56", "L364",
    "dow_base", "dow_base_adj",
    "dow", "is_holiday", "month", "tmax", "tmin", "tavg",
    "temp_range", "is_rain", "wind_lv_d", "heat_idx", "cold_idx",
    "tavg_dev", "tmax_dev", "tmin_dev",
    "dmax_L1", "dmin_L1", "dmax_L7", "dmin_L7", "dmed_L1",
    "dmean_ma7", "dmean_ma28",
    "rest_ratio", "rest_factor",
]


def slot_to_time(d: pd.Series) -> pd.Series:
    """时段序号 -> 'HH:MM'。"""
    return (d // 4).astype(int).astype(str).str.zfill(2) + ":" + \
           (d % 4 * 15).astype(int).astype(str).str.zfill(2)


def main():
    np.random.seed(SEED)

    # ---------------------------------------------------------- 训练侧
    df = pd.read_csv(ROOT / "analysis/cache/load.csv", parse_dates=["ts", "date"])
    df = df.sort_values("ts").reset_index(drop=True)
    df = F.decompose(df)                      # y_base = 去检修折减后的潜在负荷
    tr = F.clean_outliers(df)                 # 两层异常检测（只置空，不删行）
    daily_hist = F.add_daily_lags(F.build_daily(tr))
    prof = F.build_shape_profile(tr)

    F.DAY_FEATS[:] = FINAL_DAY_FEATS
    fc = LoadForecaster(prof).fit(tr, daily_hist)
    print(f"[train] 训练样本 {len(tr)} 行 / {len(daily_hist)} 天；"
          f"日水平特征 {len(fc.level_feats)} 个，残差特征 {len(fc.feature_cols)} 个")

    # ---------------------------------------------------------- 预测侧
    fut = pd.read_csv(ROOT / "analysis/cache/test_features.csv", parse_dates=["ts", "date"])
    fut = fut.sort_values("ts").reset_index(drop=True)
    print(f"[test]  预测窗口 {fut['ts'].min()} ~ {fut['ts'].max()}，共 {len(fut)} 行 "
          f"（{fut['date'].nunique()} 天），其中检修点 {int(fut['is_maint'].sum())} 个")

    daily_fut = make_future_daily(daily_hist, fut)
    daily_fut = fc.forecast_daily_levels(daily_hist, daily_fut)

    hist_values = tr["y_base"].to_numpy(dtype=float)
    pred = fc.forecast(fut, daily_fut, hist_values)

    # ---------------------------------------------------------- 15 分钟预测输出
    out = pd.DataFrame({
        "ts": pred["ts"],
        "date": pred["date"],
        "slot": pred["slot"],
        "day_type": pred["day_type"],
        "dow": pred["dow"],
        "is_holiday": pred["is_holiday"],
        "tmax": pred["tmax"],
        "tmin": pred["tmin"],
        "is_rain": pred["is_rain"],
        "y_pred": pred["y_pred"].round(2),
        "y_pred_base": pred["y_pred_base"].round(2),
        "level_pred": pred["level_pred"].round(2),
        "shape": pred["shape"].round(5),
        "resid_pred": pred["resid_pred"].round(6),
        "maint": pred["maint"],
        "state": pred["state"],
        "is_maint": pred["is_maint"],
    })
    out.to_csv(RESULT_DIR / "forecast_10d.csv", index=False, encoding="utf-8-sig")
    print(f"[out]   forecast_10d.csv  {out.shape}")

    # ---------------------------------------------------------- 日极值
    # (a) 序列法：直接从 15 分钟预测聚合（剔除全部检修点，含半开）
    #     检修时段负荷被人为压低/归零，不代表真实日极值，故不参与极值统计
    clean = pred[(pred["maint"] >= 0.99)]
    agg = clean.groupby("date").agg(
        series_max=("y_pred", "max"),
        series_min=("y_pred", "min"),
        series_mean=("y_pred", "mean"),
    ).reset_index()
    idx_max = clean.groupby("date")["y_pred"].idxmax()
    idx_min = clean.groupby("date")["y_pred"].idxmin()
    agg["series_max_time"] = clean.loc[idx_max.values, "ts"].dt.strftime("%Y-%m-%d %H:%M").values
    agg["series_min_time"] = clean.loc[idx_min.values, "ts"].dt.strftime("%Y-%m-%d %H:%M").values

    # (b) 独立极值模型：直接回归日最大/最小与出现时段
    #     极值模型需要 d_mean/d_max/d_min/d_med，预测期由 level_pred 与
    #     历史稳健比例推算（与 forecast_daily_levels 内部保持一致）
    R = fc.daily_ratios
    daily_fut["d_mean"] = daily_fut["level_pred"]
    daily_fut["d_max"] = daily_fut["level_pred"] * R["max"]
    daily_fut["d_min"] = daily_fut["level_pred"] * R["min"]
    daily_fut["d_med"] = daily_fut["level_pred"] * R["med"]
    ex = ExtremumForecaster().fit(tr, daily_hist)
    ex_pred = ex.predict(daily_fut)
    ex_pred["model_max_time"] = slot_to_time(ex_pred["slot_max"].astype(int))
    ex_pred["model_min_time"] = slot_to_time(ex_pred["slot_min"].astype(int))

    ext = agg.merge(
        ex_pred[["date", "y_max", "y_min", "slot_max", "slot_min",
                 "model_max_time", "model_min_time"]],
        on="date", how="left")
    ext = ext.rename(columns={"y_max": "model_max", "y_min": "model_min",
                              "slot_max": "model_slot_max", "slot_min": "model_slot_min"})
    ext["day_type"] = ext["date"].dt.dayofweek.map(
        lambda x: "weekend" if x >= 5 else "workday")
    ext["dow"] = ext["date"].dt.dayofweek
    ext["level_pred"] = daily_fut["level_pred"].to_numpy()
    ext["rest_ratio"] = daily_fut["rest_ratio"].to_numpy()
    cols = ["date", "dow", "day_type", "series_max", "series_max_time",
            "series_min", "series_min_time", "series_mean",
            "model_max", "model_max_time", "model_min", "model_min_time",
            "model_slot_max", "model_slot_min", "level_pred", "rest_ratio"]
    ext = ext[cols].round(2)
    ext.to_csv(RESULT_DIR / "daily_extremes.csv", index=False, encoding="utf-8-sig")
    print(f"[out]   daily_extremes.csv  {ext.shape}")
    print()
    print(ext[["date", "day_type", "series_max", "series_max_time",
               "series_min", "series_min_time", "model_max", "model_min"]].to_string(index=False))

    # 供绘图/报告使用的辅助文件
    np.save(ROOT / "analysis/cache/_final_level_pred.npy",
            daily_fut["level_pred"].to_numpy(dtype=float))
    print("\n完成。")


if __name__ == "__main__":
    main()
