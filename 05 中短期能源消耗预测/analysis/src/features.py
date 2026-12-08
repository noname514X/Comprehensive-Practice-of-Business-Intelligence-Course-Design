# -*- coding: utf-8 -*-
"""特征工程层。

核心思路（level-shape 分解）：
    负荷 y(t) = 日负荷水平 L(d) x 时段形状 S(d, slot) x 检修折减 M(t)
其中
  * L(d)  日平均负荷水平（受季节、气象、工作日/节假日影响）
  * S(d)  96 点日内形态（受季节、时刻、天气类型影响）
  * M(t)  检修工单导致的折减（全开->0，半开->0.51）

解耦后分别建模，可显著降低预测难度并提升可解释性。

【因果性保证】预测未来 10 天时，未来时刻的负荷真值不可用，因此所有滞后类
特征必须采用"递归回填"策略——预测出的值立即写入序列，供后续时点使用。
本模块提供统一的因果特征构造函数，训练与预测共用同一套逻辑，避免
训练/推理不一致（train-serving skew）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calendar_map  # noqa: E402

SLOTS = 96
SHAPE_KEYS = ["month", "day_type", "slot"]

# 日级模型特征
DAY_FEATS = [
    "L1", "L2", "L3", "L7", "L14", "L28", "L56", "L364",
    "dow_base", "dow_base_adj",
    "dow", "is_holiday", "month", "tmax", "tmin", "tavg",
    "temp_range", "is_rain", "wind_lv_d", "heat_idx", "cold_idx",
    "tavg_dev", "tmax_dev", "tmin_dev",
    "cny_offset", "is_cny_window", "is_cny_peak", "is_covid",
    "is_rest_day", "is_low_day", "rest_ratio", "rest_factor",
    "dmax_L1", "dmin_L1", "dmax_L7", "dmin_L7", "dmed_L1",
    "dmean_ma7", "dmean_ma28",
]
# 15 分钟级残差模型特征
RESID_FEATS = [
    "base_pred", "level_pred", "shape", "tmax", "tmin", "tavg",
    "is_rain", "wind_lv_d", "month", "slot", "dow",
    "is_holiday", "is_weekend", "temp_range", "heat_idx", "cold_idx",
    "wk1", "wk2", "lag1", "lag4", "lag24", "lag96",
    "roll_mean_4", "roll_mean_96", "roll_std_96",
]
DAY_LAG_SPECS = {  # 特征名 -> (统计量, 滞后天数)
    "L1": ("d_mean", 1), "L2": ("d_mean", 2), "L3": ("d_mean", 3),
    "L7": ("d_mean", 7), "L14": ("d_mean", 14), "L28": ("d_mean", 28),
    "L56": ("d_mean", 56), "L364": ("d_mean", 364),
    "dmax_L1": ("d_max", 1), "dmin_L1": ("d_min", 1),
    "dmax_L7": ("d_max", 7), "dmin_L7": ("d_min", 7),
    "dmed_L1": ("d_med", 1),
}


# ------------------------------------------------------------------ 异常清洗
def clean_outliers(df: pd.DataFrame, thresh: float = 6.0,
                   dip_ratio: float = 0.85, dip_window: int = 9) -> pd.DataFrame:
    """两层异常检测与标记（不删除，只置为缺失）。

    第一层（全局稳健 z 分数）：
      估计每个 slot（时刻）的稳健中心与尺度（MAD），
      计算归一化比值 r = y_base / 日均值，|z| > thresh 判为离群。

    第二层（局部跌落检测）：
      数据中存在“单点骤降后恢复”的尖刺（如 2021-04-30 多个 15 分钟点
      从 19 万骤降到 9 万）。这类点相对于自身邻域仍属少数，
      用滚动中位数比值 dip_ratio 捕捉，对孤立点更敏感。

    被标记的点令 y_base = NaN（视同缺失），使后续稳健统计自动规避。
    """
    d = df.copy()
    d["dmean_map"] = d.groupby("date")["y_base"].transform("mean")
    ok = d["y_base"].notna() & (d["dmean_map"] > 0)
    d["r"] = np.where(ok, d["y_base"] / d["dmean_map"], np.nan)

    def _mad_center_scale(s: pd.Series):
        med = s.median()
        mad = (s - med).abs().median()
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale <= 0:
            scale = s.std() or 1.0
        return med, scale

    stats = d.groupby("slot")["r"].apply(_mad_center_scale)
    med = d["slot"].map(stats.map(lambda x: x[0]))
    scale = d["slot"].map(stats.map(lambda x: x[1]))
    d["robust_z"] = (d["r"] - med) / scale
    d["is_outlier"] = (d["robust_z"].abs() > thresh).astype(int)

    # 第二层：局部跌落（仅对原始负荷判定，且要求该点非检修）
    v = d["y"].to_numpy(dtype=float)
    roll_med = pd.Series(v).rolling(dip_window, center=True, min_periods=3).median().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        dip = np.where(roll_med > 0, v / roll_med, np.nan)
    d["dip_ratio"] = dip
    is_dip = (dip < dip_ratio) & (d["maint"] >= 0.99).to_numpy() & np.isfinite(dip)
    d["is_dip"] = is_dip.astype(int)

    d["y_base"] = d["y_base"].where((d["is_outlier"] == 0) & (d["is_dip"] == 0))
    d["is_anomaly"] = ((d["is_outlier"] == 1) | (d["is_dip"] == 1)).astype(int)
    return d


def decompose(df: pd.DataFrame) -> pd.DataFrame:
    """把含检修的原始负荷拆成潜在负荷 y_base 与折减系数 maint。"""
    df = df.copy()
    df["y_base"] = df["y"].astype(float)
    half = df["maint"].between(0.3, 0.8)
    df.loc[half, "y_base"] = df.loc[half, "y"] / df.loc[half, "maint"]
    # 全开（停机）时段无潜在负荷信息 -> 记为缺失，由形状 + 日水平推算
    df.loc[df["maint"] <= 0.05, "y_base"] = np.nan
    df.loc[df["y"] <= 0, "y_base"] = np.nan
    return df


# ------------------------------------------------------------------ 日级聚合
def build_daily(df: pd.DataFrame) -> pd.DataFrame:
    """按日聚合负荷水平（去检修化后的潜在负荷），并附加气象与日历特征。"""
    valid = df[df["y_base"].notna()]
    clean = df[df["maint"] >= 0.99]
    d = valid.groupby("date")["y_base"].agg(d_mean="mean", n_obs="size")
    ext = clean.groupby("date")["y"].agg(d_max="max", d_min="min", d_med="median")
    d = d.join(ext)
    d = d[d["n_obs"] >= 40]
    wx = df.groupby("date")[["tmax", "tmin", "tavg", "temp_range",
                             "is_rain", "wind_lv_d"]].first()
    d = d.join(wx)
    d["dow"] = d.index.dayofweek
    d["is_holiday"] = df.groupby("date")["is_holiday"].first()
    d["is_covid"] = df.groupby("date")["is_covid"].first()
    d["cny_offset"] = df.groupby("date")["cny_offset"].first()
    d["is_cny_window"] = df.groupby("date")["is_cny_window"].first()
    d["is_cny_peak"] = df.groupby("date")["is_cny_peak"].first()
    d["day_type"] = df.groupby("date")["day_type"].first()
    d["month"] = d.index.month
    d["heat_idx"] = np.maximum(d["tmax"] - 26.0, 0.0)
    d["cold_idx"] = np.maximum(8.0 - d["tmin"], 0.0)
    d["tavg_dev"] = d["tavg"] - d.groupby("month")["tavg"].transform("mean")
    d["tmax_dev"] = d["tmax"] - d.groupby("month")["tmax"].transform("mean")
    d["tmin_dev"] = d["tmin"] - d.groupby("month")["tmin"].transform("mean")
    d.index.name = "date"
    d = d.reset_index()
    # ---- 数据驱动的日历：推断实际休息日与折减比（替代不可靠的官方日历）
    d = calendar_map.infer_rest_days(d)
    return d


def _holiday_ratio(d: pd.DataFrame) -> pd.Series:
    """节假日折减系数（按星期几分别估计的稳健中位数比）。

    观测数据显示不同星期的节假日折减幅度不同（周一约 0.88，周三约 0.77），
    因此不能用单一全局系数。
    """
    ratio = {}
    for dw in range(7):
        nb = d[(d["dow"] == dw) & (d["is_holiday"] == 0)]["d_mean"].median()
        hl = d[(d["dow"] == dw) & (d["is_holiday"] == 1)]["d_mean"].median()
        if np.isfinite(nb) and np.isfinite(hl) and nb > 0:
            ratio[dw] = float(np.clip(hl / nb, 0.55, 1.0))
    if not ratio:
        return pd.Series(1.0, index=d.index)
    default = float(np.median(list(ratio.values())))
    return d["dow"].map(ratio).fillna(default)


def add_daily_lags(d: pd.DataFrame) -> pd.DataFrame:
    """为日级表添加滞后与移动平均特征（严格因果，只用过去信息）。"""
    d = d.sort_values("date").reset_index(drop=True).copy()
    means = d["d_mean"].to_numpy(dtype=float)
    maxs = d["d_max"].to_numpy(dtype=float)
    mins = d["d_min"].to_numpy(dtype=float)
    meds = d["d_med"].to_numpy(dtype=float)
    for name, (stat, lag) in DAY_LAG_SPECS.items():
        arr = {"d_mean": means, "d_max": maxs, "d_min": mins, "d_med": meds}[stat]
        vals = np.full(len(d), np.nan)
        vals[lag:] = arr[:-lag]
        d[name] = vals
    d["dmean_ma7"] = _rolling_mean(means, 7, 3)
    d["dmean_ma28"] = _rolling_mean(means, 28, 7)
    # 同星期几基准（仅用当前日之前的同星期几、非休息日样本）
    d["dow_base"] = _same_dow_median(
        means, d["dow"].to_numpy(), d["is_rest_day"].to_numpy(), window=8)
    d["dow_base_adj"] = d["dow_base"]
    return d


def _same_dow_median(means: np.ndarray, dow: np.ndarray,
                     is_rest: np.ndarray, window: int = 8) -> np.ndarray:
    """同星期几的历史中位数基线（因果：只用当前日之前的同星期几样本）。

    排除休息日样本，使基线代表“正常工作日”的负荷水平，
    休息日的折减幅度就自然体现在 rest_ratio / rest_factor 中。
    """
    out = np.full(len(means), np.nan)
    buckets: dict[int, list[int]] = {}
    for i in range(len(means)):
        b = buckets.get(dow[i], [])
        if b:
            vals = means[b[-window:]]
            vals = vals[np.isfinite(vals)]
            if len(vals):
                out[i] = np.median(vals)
        buckets.setdefault(dow[i], []).append(i)
    return out


def _rolling_mean(arr: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """因果滚动均值：第 i 位使用 arr[i-window:i]，不足 min_periods 则为 NaN。"""
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        seg = arr[max(0, i - window):i]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= min_periods:
            out[i] = seg.mean()
    return out


# ------------------------------------------------------------------ 形状轮廓
def build_shape_profile(df: pd.DataFrame) -> pd.DataFrame:
    """估计 (month, day_type, slot) 的归一化日内形态中位数。"""
    d = df.copy()
    d["dmean_map"] = d.groupby("date")["y_base"].transform("mean")
    ok = d["y_base"].notna() & (d["dmean_map"] > 0)
    d = d[ok]
    d["r"] = d["y_base"] / d["dmean_map"]
    prof = d.groupby(SHAPE_KEYS)["r"].median().reset_index()
    prof["r"] = prof["r"] / prof.groupby(["month", "day_type"])["r"].transform("mean")
    return prof


def apply_shape(df: pd.DataFrame, prof: pd.DataFrame) -> np.ndarray:
    """把形状轮廓映射回每一行；缺失时逐级回退（月末->工作日->全局槽位）。"""
    idx = pd.MultiIndex.from_frame(df[SHAPE_KEYS])
    s = prof.set_index(SHAPE_KEYS)["r"].reindex(idx)
    fb = prof[prof["day_type"] == "workday"].set_index(["month", "slot"])["r"]
    fb_idx = pd.MultiIndex.from_arrays([df["month"], df["slot"]])
    s = s.fillna(pd.Series(fb.reindex(fb_idx).values, index=s.index))
    glob = prof.groupby("slot")["r"].mean()
    s = s.fillna(pd.Series(glob.reindex(df["slot"]).values, index=s.index)).fillna(1.0)
    return s.to_numpy(dtype=float)


# ------------------------------------------------------------------ 15min 滞后
SLOT_LAG_SPECS = {
    "wk1": SLOTS * 7,
    "wk2": SLOTS * 14,
    "lag1": 1,
    "lag4": 4,
    "lag24": 24,
    "lag96": SLOTS,
}


def add_slot_lags(df: pd.DataFrame, value_col: str = "y_base") -> pd.DataFrame:
    """给 15 分钟主表添加滞后与滚动统计特征（严格因果）。

    训练时 value_col 中缺失的时段（停机/缺测）保持 NaN；
    预测时由 forecast_recursive 用递归回填后的序列调用。
    """
    d = df.sort_values("ts").reset_index(drop=True).copy()
    v = d[value_col].to_numpy(dtype=float)
    n = len(v)
    for name, lag in SLOT_LAG_SPECS.items():
        vals = np.full(n, np.nan)
        if lag < n:
            vals[lag:] = v[:-lag]
        d[name] = vals
    d["roll_mean_4"] = _rolling_mean(v, 4, 2)
    d["roll_mean_96"] = _rolling_mean(v, SLOTS, 8)
    d["roll_std_96"] = _rolling_std(v, SLOTS, 8)
    return d


def _rolling_std(arr: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        seg = arr[max(0, i - window):i]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= min_periods:
            out[i] = seg.std()
    return out


class RecursiveSlotFeatures:
    """递归回填的 15 分钟滞后特征生成器。

    预测窗口内第 i 个时点的特征依赖前序时点的预测值，
    因此需要边预测边回填，本类封装该过程。
    """

    def __init__(self, hist_values: np.ndarray):
        self.values = np.asarray(hist_values, dtype=float).copy()

    def features_at(self, global_idx: int) -> dict:
        """global_idx: 全局行号（历史长度 + 预测内偏移）。返回该行的滞后特征。"""
        v = self.values
        out = {}
        for name, lag in SLOT_LAG_SPECS.items():
            j = global_idx - lag
            out[name] = v[j] if 0 <= j < len(v) else np.nan
        w4 = v[max(0, global_idx - 4):global_idx]
        w4 = w4[np.isfinite(w4)]
        out["roll_mean_4"] = w4.mean() if len(w4) >= 2 else np.nan
        w96 = v[max(0, global_idx - SLOTS):global_idx]
        w96 = w96[np.isfinite(w96)]
        out["roll_mean_96"] = w96.mean() if len(w96) >= 8 else np.nan
        out["roll_std_96"] = w96.std() if len(w96) >= 8 else np.nan
        return out

    def push(self, value: float):
        """回填一个预测值。"""
        self.values = np.append(self.values, float(value))
