# -*- coding: utf-8 -*-
"""日历层：由历史负荷数据反推"实际休息日"，并据此构造日历特征。

【为什么需要】
官方节假日日历无法直接套用：数据中很多法定节假日（含调休上班日）
的负荷与普通工作日无异，而大量"实际休息日"未在官方日历中体现。
若强行使用官方日历作为特征，模型会学到错误映射。

【做法】
1. 计算每个自然日的负荷水平 d_mean；
2. 以"同月 + 同星期几"的中位数为参考基线，算出偏离比 ratio；
3. 结合"同星期几的连续休息段"（连续 2 天以上 ratio < 阈值）识别
   真正的负荷低谷日，构造 rest_day（休息日）标记；
4. 剔除 COVID 管控期（结构性异常，非日历效应）后重新估计。

输出的日历特征：
   dow / is_weekend / is_holiday（官方） / is_rest_day（数据推断）
   rest_ratio（相对同星期几基线的折减比）
   cny_offset / is_cny_window（春节效应）
   is_covid（疫情管控期）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CNY_DATES, CNY_WINDOW, COVID_PERIODS, HOLIDAYS  # noqa: E402

REST_THRESHOLD = 0.90      # 相对基线的负荷比低于此值视为"休息日"
MIN_RUN = 2                 # 连续休息段的最短长度
BASELINE_MONTH = True       # 基线是否按 (月, 星期几) 估计


def _covid_mask(dates: pd.Series) -> np.ndarray:
    out = np.zeros(len(dates), dtype=bool)
    for start, end in COVID_PERIODS:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        out |= ((dates >= s) & (dates <= e)).to_numpy()
    return out


def infer_rest_days(daily: pd.DataFrame) -> pd.DataFrame:
    """从日级负荷推断实际休息日与折减比。

    daily 需包含 date / d_mean / dow / is_holiday / is_covid 等列。
    """
    d = daily.sort_values("date").reset_index(drop=True).copy()
    d["month"] = d["date"].dt.month

    # ---- 参考基线：同(月份, 星期几)的中位数，排除官方节假日与疫情期
    ref = d[(d["is_holiday"] == 0) & (d.get("is_covid", 0) == 0)]
    if BASELINE_MONTH:
        b = ref.groupby(["month", "dow"])["d_mean"].median()
        base = [b.get((m, dw), np.nan) for m, dw in zip(d["month"], d["dow"])]
    else:
        b = ref.groupby("dow")["d_mean"].median()
        base = [b.get(dw, np.nan) for dw in d["dow"]]
    d["ref_base"] = base
    with np.errstate(divide="ignore", invalid="ignore"):
        d["rest_ratio"] = np.where(d["ref_base"] > 0, d["d_mean"] / d["ref_base"], np.nan)

    # ---- 迭代两轮：首轮基线可能被少数低负荷日拉低（反之亦然），
    #      用第一轮识别出的低谷日重新估计基线，再算一次偏离比
    for _ in range(2):
        low0 = (d["rest_ratio"] < REST_THRESHOLD).fillna(False)
        ok = ref[(~low0.loc[ref.index])]
        if BASELINE_MONTH:
            b2 = ok.groupby(["month", "dow"])["d_mean"].median()
            base2 = [b2.get((m, dw), np.nan) for m, dw in zip(d["month"], d["dow"])]
        else:
            b2 = ok.groupby("dow")["d_mean"].median()
            base2 = [b2.get(dw, np.nan) for dw in d["dow"]]
        # 基线缺失时回退到第一轮
        base2 = [x if np.isfinite(x) else y for x, y in zip(base2, d["ref_base"])]
        d["ref_base"] = base2
        with np.errstate(divide="ignore", invalid="ignore"):
            d["rest_ratio"] = np.where(d["ref_base"] > 0, d["d_mean"] / d["ref_base"], np.nan)

    # ---- 连续低谷段识别：ratio 低于阈值的连续天数为 >= MIN_RUN 则整段判为休息段
    low = (d["rest_ratio"] < REST_THRESHOLD).fillna(False).to_numpy()
    covid = d["is_covid"].to_numpy() if "is_covid" in d else np.zeros(len(d), bool)
    low = low & (~covid)

    rest = np.zeros(len(d), dtype=bool)
    i = 0
    while i < len(d):
        if low[i]:
            j = i
            while j + 1 < len(d) and low[j + 1]:
                j += 1
            if (j - i + 1) >= MIN_RUN:
                rest[i:j + 1] = True
            i = j + 1
        else:
            i += 1
    d["is_rest_day"] = rest.astype(int)
    # 单日低谷（长度 1）也作为弱休息信号标记
    d["is_low_day"] = ((d["rest_ratio"] < REST_THRESHOLD) & (~covid)).fillna(False).astype(int)

    # ---- 休息日的折减比（用于修正基线）
    ratio = {}
    for dw in range(7):
        nb = d[(d["dow"] == dw) & (d["is_rest_day"] == 0) & (d["is_covid"] == 0)]["d_mean"].median()
        rl = d[(d["dow"] == dw) & (d["is_rest_day"] == 1)]["rest_ratio"].median()
        if np.isfinite(nb) and nb > 0 and np.isfinite(rl):
            ratio[dw] = float(np.clip(rl, 0.5, 1.0))
    default = float(np.median(list(ratio.values()))) if ratio else 0.85
    d["rest_factor"] = d["dow"].map(ratio).fillna(default)
    # 仅休息日使用折减；非休息日为 1
    d["rest_factor"] = np.where(d["is_rest_day"] == 1, d["rest_factor"], 1.0)
    d["rest_factor_dow"] = d["dow"].map(ratio).fillna(default)
    return d


def project_rest_days(daily: pd.DataFrame, fut_dates: pd.Series) -> pd.DataFrame:
    """为预测窗口的日期推断休息日特征。

    预测期的负荷未知，无法直接观测休息日，因此用历史统计外推：
      * 官方节假日 -> 一定视为休息日
      * 其余日期 -> 依据历史中“该(月份, 星期几)成为休息日的频率”判断
      * rest_ratio / rest_factor 取该(月份, 星期几)的历史中位值
    """
    d = daily.sort_values("date").reset_index(drop=True)
    fut = pd.DataFrame({"date": pd.to_datetime(fut_dates).values})
    fut["month"] = fut["date"].dt.month
    fut["dow"] = fut["date"].dt.dayofweek
    fut["is_holiday"] = fut["date"].map(
        lambda x: 1 if x.strftime("%Y-%m-%d") in HOLIDAYS else 0)

    # (month, dow) -> 休息日频率 / rest_ratio 中位 / rest_factor 中位
    rate, rratio, rfactor = {}, {}, {}
    for (m, dw), g in d.groupby(["month", "dow"]):
        rate[(m, dw)] = float(g["is_rest_day"].mean())
        sub = g[g["is_rest_day"] == 1]
        rratio[(m, dw)] = float(sub["rest_ratio"].median()) if len(sub) else 1.0
        rfactor[(m, dw)] = float(sub["rest_factor"].median()) if len(sub) else 1.0
    # 退化到 dow 级别
    for dw, g in d.groupby("dow"):
        rate.setdefault(("*", dw), float(g["is_rest_day"].mean()))
        sub = g[g["is_rest_day"] == 1]
        rratio.setdefault(("*", dw), float(sub["rest_ratio"].median()) if len(sub) else 1.0)
        rfactor.setdefault(("*", dw), float(sub["rest_factor"].median()) if len(sub) else 1.0)

    def _get(tbl, m, dw, default=0.0):
        return tbl.get((m, dw), tbl.get(("*", dw), default))

    fut["rest_rate"] = [_get(rate, m, dw, 0.0) for m, dw in zip(fut["month"], fut["dow"])]
    fut["is_rest_day"] = ((fut["is_holiday"] == 1) | (fut["rest_rate"] > 0.5)).astype(int)
    fut["is_low_day"] = fut["is_rest_day"]
    fut["rest_ratio"] = [_get(rratio, m, dw, 1.0) for m, dw in zip(fut["month"], fut["dow"])]
    fut["rest_factor"] = [_get(rfactor, m, dw, 1.0) for m, dw in zip(fut["month"], fut["dow"])]
    fut["rest_ratio"] = np.where(fut["is_rest_day"] == 1, fut["rest_ratio"], 1.0)
    fut["rest_factor"] = np.where(fut["is_rest_day"] == 1, fut["rest_factor"], 1.0)
    return fut.drop(columns=["rest_rate"])


def cny_offset(ts: pd.Timestamp) -> int:
    """距离最近一个春节的天数（负=年前，正=年后）。"""
    day = ts.normalize()
    best = None
    for c in CNY_DATES:
        delta = (day - pd.Timestamp(c)).days
        if best is None or abs(delta) < abs(best):
            best = delta
    return int(best) if best is not None else 999


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """日历 / 时间 / 气象衍生特征（含春节与疫情窗口）。"""
    ts = df["ts"]
    df["slot"] = ts.dt.hour * 4 + ts.dt.minute // 15
    df["hour"] = ts.dt.hour
    df["minute"] = ts.dt.minute
    df["dow"] = ts.dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_holiday"] = ts.map(lambda x: 1 if x.strftime("%Y-%m-%d") in HOLIDAYS else 0)
    df["day_type"] = np.where(df["is_holiday"] == 1, "holiday",
                       np.where(df["is_weekend"] == 1, "weekend", "workday"))
    df["month"] = ts.dt.month
    df["dayofyear"] = ts.dt.dayofyear
    df["weekofyear"] = ts.dt.isocalendar().week.astype(int)
    df["is_peak_period"] = ((df["hour"] >= 8) & (df["hour"] < 22)).astype(int)
    df["temp_feel"] = df["tavg"]
    df["temp_range"] = df["tmax"] - df["tmin"]
    df["is_rain"] = df["wx_day"].map(
        lambda s: 1 if any(k in str(s) for k in ("雨", "雪", "雷")) else 0
    )
    df["heat_idx"] = np.maximum(df["tmax"] - 26.0, 0.0)
    df["cold_idx"] = np.maximum(8.0 - df["tmin"], 0.0)

    # 春节与疫情窗口
    df["cny_offset"] = ts.map(cny_offset)
    lo, hi = CNY_WINDOW
    df["is_cny_window"] = ((df["cny_offset"] >= lo) & (df["cny_offset"] <= hi)).astype(int)
    df["is_cny_peak"] = (df["cny_offset"].abs() <= 3).astype(int)
    covid = np.zeros(len(df), dtype=int)
    for start, end in COVID_PERIODS:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        covid |= ((ts >= s) & (ts <= e + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))).to_numpy()
    df["is_covid"] = covid
    return df
