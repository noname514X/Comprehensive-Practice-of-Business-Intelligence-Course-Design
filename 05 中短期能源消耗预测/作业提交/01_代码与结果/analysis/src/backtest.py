# -*- coding: utf-8 -*-
"""回测脚本：严格模拟真实预测场景。

场景设定（与最终交付一致）：
  * 训练数据截止 T 日凌晨（不含 T 日负荷）
  * 需要预测 [T, T+9] 共 10 天、15 分钟粒度
  * 未来期的气象数据已知（来自附件2），工单已知（来自附件3）
  * 未来期的日负荷水平无法直接观测 -> L(d) 由日级模型预测
  * 15 分钟滞后特征采用递归回填

输出：各切点的精度指标、基准对比、分时段误差、逐日误差。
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
from model import LoadForecaster, ExtremumForecaster, metrics  # noqa: E402

pd.set_option("display.width", 220)


def make_future_daily(history_daily: pd.DataFrame, future_15: pd.DataFrame) -> pd.DataFrame:
    """构造预测窗口的日级特征表。

    日级滞后特征（L1/L2/...）依赖历史日均值；若预测跨天，则需要把
    模型预测出的日均值作为后续日期的滞后值（递归）。
    """
    hist = history_daily.sort_values("date").reset_index(drop=True).copy()
    fut = future_15.groupby("date").agg(
        tmax=("tmax", "first"), tmin=("tmin", "first"), tavg=("tavg", "first"),
        temp_range=("temp_range", "first"), is_rain=("is_rain", "first"),
        wind_lv_d=("wind_lv_d", "first"),
        dow=("dow", "first"), is_holiday=("is_holiday", "first"),
        day_type=("day_type", "first"),
        cny_offset=("cny_offset", "first"), is_cny_window=("is_cny_window", "first"),
        is_cny_peak=("is_cny_peak", "first"), is_covid=("is_covid", "first"),
    ).reset_index()
    fut["month"] = fut["date"].dt.month
    fut["heat_idx"] = np.maximum(fut["tmax"] - 26.0, 0.0)
    fut["cold_idx"] = np.maximum(8.0 - fut["tmin"], 0.0)
    # 温度距平：使用训练期同月均值（气候基准，历史信息）
    base = hist.groupby("month")[["tavg", "tmax", "tmin"]].mean()
    for c in ("tavg", "tmax", "tmin"):
        fut[f"{c}_dev"] = fut[c] - fut["month"].map(base[c])
    # 休息日特征：数据驱动外推
    import calendar_map
    proj = calendar_map.project_rest_days(history_daily, fut["date"])
    fut = fut.drop(columns=[c for c in ("is_rest_day", "is_low_day",
                                         "rest_ratio", "rest_factor")
                             if c in fut.columns], errors="ignore")
    fut = fut.merge(proj[["date", "is_rest_day", "is_low_day",
                          "rest_ratio", "rest_factor"]], on="date", how="left")
    return fut


def run_backtest(df: pd.DataFrame, cut_date: str, horizon: int = 10, verbose=True):
    """在 cut_date（含）之前训练，预测其后 horizon 天。"""
    cut = pd.Timestamp(cut_date)
    tr = df[df["ts"] < cut].copy().reset_index(drop=True)
    fut = df[(df["ts"] >= cut) & (df["ts"] < cut + pd.Timedelta(days=horizon))].copy()
    fut = fut.reset_index(drop=True)
    if fut.empty:
        raise ValueError("回测区间为空")

    # ---- 训练侧：异常清洗 + 日级表（只含历史）
    tr = F.clean_outliers(tr)
    daily_hist = F.add_daily_lags(F.build_daily(tr))
    prof = F.build_shape_profile(tr)
    fc = LoadForecaster(prof).fit(tr, daily_hist)

    # ---- 预测侧：未来日级表 + 递归日滞后
    daily_fut = make_future_daily(daily_hist, fut)
    daily_fut = fc.forecast_daily_levels(daily_hist, daily_fut)

    # ---- 15 分钟递归预测
    hist_values = tr["y_base"].to_numpy(dtype=float)
    pred = fc.forecast(fut, daily_fut, hist_values)
    pred = pred.merge(fut[["ts", "y", "maint", "state"]].rename(columns={"y": "y_true"}),
                      on="ts", how="left")

    res = metrics(pred["y_true"], pred["y_pred"])
    # 剔除真值中的异常点（数据采集扰动），单独统计——这才是真实可比的精度
    pc = pred.copy()
    pc["maint"] = pc["maint_x"] if "maint_x" in pc.columns else pc["maint_y"]
    pc["y"] = pc["y_true"]
    pred_c = F.clean_outliers(pc)
    res_clean = metrics(pred_c.loc[pred_c["is_anomaly"] == 0, "y_true"],
                        pred_c.loc[pred_c["is_anomaly"] == 0, "y_pred"])
    if verbose:
        print(f"  [{cut_date}] n={res.get('n'):4d}  MAPE={res.get('MAPE'):6.3f}%  "
              f"MAE={res.get('MAE'):8.0f}  RMSE={res.get('RMSE'):8.0f}  R2={res.get('R2'):.4f}"
              f"   | 清洗后 MAPE={res_clean.get('MAPE'):6.3f}%")
    res["MAPE_clean"] = res_clean.get("MAPE")
    res["MAE_clean"] = res_clean.get("MAE")
    res["RMSE_clean"] = res_clean.get("RMSE")
    res["R2_clean"] = res_clean.get("R2")
    res["n_clean"] = res_clean.get("n")
    return res, pred


def _recursive_daily_levels(fc, daily_hist, daily_fut):
    """递归预测未来各日负荷水平，并把预测值作为后续日期的滞后。"""
    hist = daily_hist.sort_values("date").reset_index(drop=True).copy()
    fut = daily_fut.sort_values("date").reset_index(drop=True).copy()
    # 拼成一条序列，训练期的 d_mean 已知，预测期逐步填充
    hist["d_mean_est"] = hist["d_mean"]
    fut["d_mean_est"] = np.nan
    for k in (1, 2, 3, 7, 14, 28, 56, 364):
        hist[f"L{k}"] = hist["d_mean"].shift(k)
    for name, stat, lag in (("dmax_L1", "d_max", 1), ("dmin_L1", "d_min", 1),
                            ("dmax_L7", "d_max", 7), ("dmin_L7", "d_min", 7),
                            ("dmed_L1", "d_med", 1)):
        hist[name] = hist[stat].shift(lag)
    hist["dmean_ma7"] = hist["d_mean"].rolling(7, min_periods=3).mean()
    hist["dmean_ma28"] = hist["d_mean"].rolling(28, min_periods=7).mean()

    level_series = hist["d_mean"].tolist()
    max_series = hist["d_max"].tolist()
    min_series = hist["d_min"].tolist()
    med_series = hist["d_med"].tolist()

    outs = []
    for i in range(len(fut)):
        row = fut.iloc[i].copy()
        n = len(level_series)
        for k in (1, 2, 3, 7, 14, 28, 56, 364):
            row[f"L{k}"] = level_series[n - k] if n - k >= 0 else np.nan
        row["dmax_L1"] = max_series[n - 1] if n >= 1 else np.nan
        row["dmin_L1"] = min_series[n - 1] if n >= 1 else np.nan
        row["dmax_L7"] = max_series[n - 7] if n >= 7 else np.nan
        row["dmin_L7"] = min_series[n - 7] if n >= 7 else np.nan
        row["dmed_L1"] = med_series[n - 1] if n >= 1 else np.nan
        seg7 = np.array(level_series[-7:], dtype=float)
        seg28 = np.array(level_series[-28:], dtype=float)
        row["dmean_ma7"] = np.nanmean(seg7) if len(seg7) >= 3 else np.nan
        row["dmean_ma28"] = np.nanmean(seg28) if len(seg28) >= 7 else np.nan
        feats = fc.level_feats
        X = pd.DataFrame([{c: row.get(c, np.nan) for c in feats}])
        lp = float(fc.level_model.predict(X)[0])
        row["level_pred"] = lp
        level_series.append(lp)
        max_series.append(lp * 1.30)
        min_series.append(lp * 0.80)
        med_series.append(lp)
        outs.append(row)
    return pd.DataFrame(outs)


def main():
    df = pd.read_csv(ROOT / "analysis/cache/load.csv", parse_dates=["ts", "date"])
    df = df.sort_values("ts").reset_index(drop=True)
    df = F.decompose(df)

    cuts = ["2021-04-30", "2021-05-31", "2021-06-30", "2021-07-15",
            "2021-07-31", "2021-08-10", "2021-08-20", "2021-08-25"]
    print("=== 10 天滚动回测（递归预测）===")
    all_res, all_pred = [], []
    for c in cuts:
        r, p = run_backtest(df, c)
        r["cut"] = c
        all_res.append(r)
        all_pred.append(p)
    res = pd.DataFrame(all_res)[["cut", "n", "n_zero", "hit0", "MAE", "RMSE", "MAPE", "sMAPE", "R2",
                                "n_clean", "MAPE_clean", "MAE_clean", "RMSE_clean", "R2_clean"]]
    print()
    print(res.to_string(index=False))
    print("\n原始口径平均: MAPE=%.3f%%  MAE=%.0f  RMSE=%.0f  R2=%.4f" %
          (res["MAPE"].mean(), res["MAE"].mean(), res["RMSE"].mean(), res["R2"].mean()))
    print("清洗后平均:   MAPE=%.3f%%  MAE=%.0f  RMSE=%.0f  R2=%.4f" %
          (res["MAPE_clean"].mean(), res["MAE_clean"].mean(),
           res["RMSE_clean"].mean(), res["R2_clean"].mean()))
    res.to_csv(ROOT / "analysis/results/backtest_metrics.csv", index=False)
    pd.concat(all_pred).to_csv(ROOT / "analysis/results/backtest_predictions.csv", index=False)

    print("\n=== 基准模型对比（2021-08-22 ~ 2021-08-31，训练截止 2021-08-21）===")
    benchmark(df, "2021-08-22", 10)


def benchmark(df: pd.DataFrame, start: str, horizon: int = 10):
    """基准模型对比（同样排除真值为 0 的停机点，保证可比）。"""
    start = pd.Timestamp(start)
    truth_df = df[(df["ts"] >= start) & (df["ts"] < start + pd.Timedelta(days=horizon))]
    truth = truth_df["y"].to_numpy(dtype=float)
    s = df.set_index("ts")["y_base"]
    ts = truth_df["ts"]
    n1 = s.reindex(ts - pd.Timedelta(days=1)).to_numpy(dtype=float)
    n7 = s.reindex(ts - pd.Timedelta(days=7)).to_numpy(dtype=float)
    nmed = np.full(len(truth_df), np.nan)
    for i, t in enumerate(ts.to_numpy()):
        prev = s.reindex(pd.date_range(t - pd.Timedelta(days=7), t - pd.Timedelta(days=1),
                                      freq="15min")).dropna()
        if len(prev):
            nmed[i] = prev.median()
    for name, p in [("Persistence-1d", n1), ("Seasonal-7d", n7),
                    ("近7天同槽位中位数", nmed)]:
        m = metrics(truth, p)
        if not m or m.get("n", 0) == 0:
            print(f"  {name:20s} 无有效样本")
            continue
        print(f"  {name:20s} MAPE={m['MAPE']:6.3f}%  MAE={m['MAE']:8.0f}  RMSE={m['RMSE']:8.0f}")


if __name__ == "__main__":
    main()
