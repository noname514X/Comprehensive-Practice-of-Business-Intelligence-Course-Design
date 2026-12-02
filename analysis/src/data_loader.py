# -*- coding: utf-8 -*-
"""数据层：读取 / 清洗 / 对齐 三类数据源。

输入：
  数据/train/附件1-区域15分钟负荷数据.csv   （GBK 编码，制表符实际为逗号）
  数据/train/附件2-气象数据.csv
  数据/train/附件3：工单_train.txt
  数据/test/...                               （待预测窗口，无负荷真值）

输出（缓存到 analysis/cache/）：
  load.csv    : 15 分钟粒度主表（负荷 + 气象 + 工单 + 日历特征）
  daily.csv   : 日粒度汇总表
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    DATA_DIR, TEST_DIR, TRAIN_DIR, MAINT_FACTOR, SEED, is_holiday, slot_index,
)

CACHE = Path(__file__).resolve().parents[1] / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

WO_RE = re.compile(
    r"^(?P<kind>.*?)：负责人：(?P<owner>.*?)，\s*时间[:：]?\s*(?P<time>.*?)，\s*开关状态：(?P<state>.*)$"
)


# ------------------------------------------------------------------ 负荷
def load_load(path: Path) -> pd.DataFrame:
    """读取 15 分钟负荷。编码 GBK，列名含全角括号。"""
    df = pd.read_csv(path, encoding="gbk")
    df.columns = [c.strip().strip("\t").strip() for c in df.columns]
    tcol = [c for c in df.columns if "时间" in c][0]
    ycol = [c for c in df.columns if "功率" in c or "负荷" in c][0]
    df = df.rename(columns={tcol: "ts", ycol: "y"})
    df["ts"] = pd.to_datetime(df["ts"].astype(str).str.strip(), format="%Y/%m/%d %H:%M")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df[["ts", "y"]].sort_values("ts").reset_index(drop=True)
    df = df.drop_duplicates(subset="ts", keep="first")
    return df


# ------------------------------------------------------------------ 气象
def _parse_weather_condition(s: str) -> tuple[str, str]:
    """'多云/晴' -> ('多云','晴')。"""
    parts = [p.strip() for p in str(s).split("/")]
    if len(parts) == 1:
        return parts[0], parts[0]
    return parts[0], parts[1]


def _parse_wind(s: str) -> tuple[str, float]:
    """'北风3-4级' -> ('北风', 3.5)。"""
    s = str(s).strip()
    m = re.match(r"^(?P<dir>.*?)(?P<lv>\d+(?:[-~～]\d+)?)级", s)
    if not m:
        return s, np.nan
    lv = m.group("lv")
    if re.search(r"[-~～]", lv):
        a, b = re.split(r"[-~～]", lv)
        val = (float(a) + float(b)) / 2
    else:
        val = float(lv)
    return m.group("dir"), val


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.extract(r"(-?\d+(?:\.\d+)?)")[0], errors="coerce")


def load_weather(path: Path) -> pd.DataFrame:
    """读取逐日气象数据。日期形如 2018年1月1日。"""
    df = pd.read_csv(path, encoding="gbk")
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={
        "日期": "date", "天气状况": "wx", "最高温度": "tmax",
        "最低温度": "tmin", "白天风力风向": "wind_d", "夜晚风力风向": "wind_n",
    })
    df["date"] = pd.to_datetime(
        df["date"].astype(str).str.replace("年", "-").str.replace("月", "-").str.replace("日", ""),
        format="%Y-%m-%d",
    )
    df["tmax"] = _num(df["tmax"])
    df["tmin"] = _num(df["tmin"])
    cond = df["wx"].map(_parse_weather_condition)
    df["wx_day"] = [c[0] for c in cond]
    df["wx_night"] = [c[1] for c in cond]
    wd = df["wind_d"].map(_parse_wind)
    wn = df["wind_n"].map(_parse_wind)
    df["wind_dir_d"] = [w[0] for w in wd]
    df["wind_lv_d"] = [w[1] for w in wd]
    df["wind_dir_n"] = [w[0] for w in wn]
    df["wind_lv_n"] = [w[1] for w in wn]
    cols = ["date", "wx", "wx_day", "wx_night", "tmax", "tmin",
            "wind_dir_d", "wind_lv_d", "wind_dir_n", "wind_lv_n"]
    df = df[cols].drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)
    return df


# ------------------------------------------------------------------ 工单
def _parse_time(text: str):
    """工单时间格式杂（'2018-01-01 00:45:00' / '2018年01月30日22:15:00' /
    '2018年02月09日11点半' / '2018-02-14 11点'），统一解析并向下取整到 15 分钟。"""
    t = str(text).strip()
    t = t.replace("年", "-").replace("月", "-").replace("日", " ")
    t = re.sub(r"点半", ":30", t)
    t = re.sub(r"点(\d{1,2})(?!\d)", r":\1", t)
    t = re.sub(r"点(?!\d)", ":00", t)
    t = re.sub(r"分", "", t)
    ts = pd.to_datetime(t, errors="coerce")
    if pd.isna(ts):
        ts = pd.to_datetime(t, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    return ts


def load_workorders(path: Path) -> pd.DataFrame:
    """读取检修工单。同一时刻可能同时存在多条工单，按最严重状态归并。"""
    rows, bad = [], 0
    if not path.exists():
        return pd.DataFrame(columns=["ts", "kind", "owner", "state", "maint"])
    for line in path.read_text(encoding="gbk").splitlines():
        line = line.strip()
        if not line:
            continue
        m = WO_RE.match(line)
        if not m:
            bad += 1
            continue
        ts = _parse_time(m.group("time"))
        if pd.isna(ts):
            bad += 1
            continue
        state = m.group("state").strip()
        rows.append({
            "ts": ts.floor("15min"),
            "kind": m.group("kind").strip(),
            "owner": m.group("owner").strip(),
            "state": state,
        })
    if not rows:
        return pd.DataFrame(columns=["ts", "kind", "owner", "state", "maint"])
    wo = pd.DataFrame(rows).drop_duplicates(subset=["ts"], keep="first")
    wo["maint"] = wo["state"].map(MAINT_FACTOR).fillna(1.0)
    wo = wo.sort_values("ts").reset_index(drop=True)
    if bad:
        print(f"  [warn] 工单 {path.name}: 跳过 {bad} 行无法解析记录")
    return wo


# ------------------------------------------------------------------ 主流程
def build_dataset() -> pd.DataFrame:
    """构建训练主表：15 分钟粒度，负荷 + 气象 + 工单 + 日历特征。"""
    load = load_load(TRAIN_DIR / "附件1-区域15分钟负荷数据.csv")
    wx = load_weather(TRAIN_DIR / "附件2-气象数据.csv")
    wo = load_workorders(TRAIN_DIR / "附件3：工单_train.txt")

    # 完整 15 分钟时间轴，重采样
    df = load.set_index("ts")["y"].resample("15min").mean().rename("y").to_frame()

    # 工单对齐
    if len(wo):
        df = df.join(wo.set_index("ts")[["kind", "owner", "state", "maint"]], how="left")
    for c in ("kind", "owner", "state", "maint"):
        if c not in df:
            df[c] = np.nan
    df["maint"] = df["maint"].fillna(1.0)
    df["is_maint"] = df["state"].notna().astype(int)

    # 气象对齐（前向 + 后向填充）
    df = df.reset_index().rename(columns={"index": "ts"})
    df["date"] = df["ts"].dt.normalize()
    df = df.merge(wx, on="date", how="left")
    for c in ("tmax", "tmin", "wind_lv_d", "wind_lv_n"):
        df[c] = df[c].ffill().bfill()
    df["tavg"] = (df["tmax"] + df["tmin"]) / 2
    df = add_calendar_features(df)
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """日历 / 时间 / 气象衍生特征。"""
    ts = df["ts"]
    df["slot"] = ts.map(slot_index)
    df["hour"] = ts.dt.hour
    df["minute"] = ts.dt.minute
    df["dow"] = ts.dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_holiday"] = ts.map(lambda x: 1 if is_holiday(x) else 0)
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
    return df


def build_test_frames():
    """构造测试期（未来 10 天）的气象 / 工单 / 日历特征骨架。"""
    import config as C

    tdf = pd.read_csv(TEST_DIR / "附件1-区域15分钟负荷预测数据.csv", encoding="gbk")
    tdf.columns = [c.strip().strip("\t").strip() for c in tdf.columns]
    tcol = [c for c in tdf.columns if "时间" in c][0]
    ycol = [c for c in tdf.columns if "功率" in c or "负荷" in c][0]
    tdf["ts"] = pd.to_datetime(tdf[tcol].astype(str).str.strip(), format="%Y/%m/%d %H:%M")
    tdf["y"] = pd.to_numeric(tdf[ycol], errors="coerce")
    tdf = tdf[["ts", "y"]].copy()
    tdf["date"] = tdf["ts"].dt.normalize()

    wx = load_weather(TEST_DIR / "附件2-预测时间段内的气象数据.csv")
    wo = load_workorders(TEST_DIR / "附件3：工单_test.txt")
    out = tdf.merge(wx, on="date", how="left")
    if len(wo):
        out = out.merge(wo.set_index("ts")[["kind", "owner", "state", "maint"]], on="ts", how="left")
    for c in ("kind", "owner", "state", "maint"):
        if c not in out:
            out[c] = np.nan
    out["maint"] = out["maint"].fillna(1.0)
    out["is_maint"] = out["state"].notna().astype(int)
    out["tavg"] = (out["tmax"] + out["tmin"]) / 2
    out = add_calendar_features(out)
    return out


if __name__ == "__main__":
    df = build_dataset()
    df.to_csv(CACHE / "load.csv", index=False)
    print("主表:", df.shape)
    print(df[["ts", "y", "maint", "tmax", "tmin", "day_type"]].head())
    print("缺失负荷:", df["y"].isna().sum(), " 零值:", (df["y"] == 0).sum())
    tf = build_test_frames()
    tf.to_csv(CACHE / "test_features.csv", index=False)
    print("测试骨架:", tf.shape)
