# -*- coding: utf-8 -*-
"""模型层：日负荷水平模型 + 时段形状模型 + 残差修正 + 检修修正 + 日极值模型。

整体架构（level-shape 分解）：

    y_hat(t) = L_hat(d) * S_hat(d, slot) * (1 + r_hat(t)) * M(t)

* L_hat(d)      LightGBM 回归，预测当日平均负荷水平
* S_hat(d,slot) 形状基线（month x day_type x slot 的稳健中位数）
* r_hat(t)      LightGBM 回归，预测相对基线的乘性残差
* M(t)          检修工单折减（全开 0 / 半开 0.51）

预测采用严格递归（recursive）方式：每一步先算出该时点预测值，
立即回填到序列中供后续时点的滞后特征使用，保证训练/推理一致。
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import SEED  # noqa: E402
import features as F  # noqa: E402

LGB_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.85,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": SEED,
    "deterministic": True,
    "num_threads": 4,
}
RESID_PARAMS = {**LGB_PARAMS, "learning_rate": 0.02, "num_leaves": 31,
                "min_data_in_leaf": 80, "lambda_l2": 5.0, "feature_fraction": 0.9}
EXTREM_PARAMS = {**LGB_PARAMS, "num_leaves": 31, "min_data_in_leaf": 40}


# ================================================================== 指标
def metrics(y_true, y_pred, zero_policy: str = "exclude") -> dict:
    """精度指标。

    检修停机时段真实负荷为 0，MAPE 在分母为 0 时无定义，因此：
      * zero_policy='exclude'：把真值为 0 的点从 MAPE/MAE/RMSE 中剔除，
        另行统计停机点命中率（hit0）
      * zero_policy='include'：分母取 max(|y|, floor) 强行纳入
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt_all, yp_all = y_true[mask], y_pred[mask]
    if len(yt_all) == 0:
        return {}
    zero_mask = yt_all <= 0.0
    hit0 = float(np.mean(np.abs(yp_all[zero_mask]) < 1e-6) * 100) if zero_mask.any() else np.nan

    if zero_policy == "exclude":
        keep = ~zero_mask
        yt, yp = yt_all[keep], yp_all[keep]
    else:
        yt, yp = yt_all, yp_all
    if len(yt) == 0:
        return {"n": 0, "hit0": hit0}
    err = yp - yt
    denom = np.maximum(np.abs(yt), 1.0)
    out = {
        "n": int(len(yt)),
        "n_zero": int(zero_mask.sum()),
        "hit0": hit0,
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err) / denom) * 100),
        "sMAPE": float(np.mean(2 * np.abs(err) / (np.abs(yt) + np.abs(yp) + 1e-6)) * 100),
    }
    if yt.std() > 0:
        out["R2"] = float(1 - np.sum(err ** 2) / np.sum((yt - yt.mean()) ** 2))
    else:
        out["R2"] = np.nan
    return out


# ================================================================== 主模型
class LoadForecaster:
    """负荷预测器：日水平模型 + 形状基线 + 残差模型（递归预测）。"""

    def __init__(self, shape_profile: pd.DataFrame | None = None):
        self.prof = shape_profile
        self.level_model = None
        self.resid_model = None
        self.feature_cols: list[str] = []
        self.level_feats: list[str] = []

    # -------------------------------------------------- 训练
    def fit(self, df15: pd.DataFrame, daily: pd.DataFrame):
        """训练日水平模型与残差模型。

        日水平模型采用「相对同星期几基线的偏离比」形式：
            target = d_mean / dow_base
        相比直接回归绝对水平，比值形式天然吸收了季节与星期效应，
        对节假日、疫情等大幅下移的时段更稳健。
        """
        d = daily.copy().sort_values("date").reset_index(drop=True)
        lab = df15.groupby("date")["y_base"].mean().rename("target_level")
        d = d.merge(lab, left_on="date", right_index=True, how="inner")
        d = d.sort_values("date").reset_index(drop=True)

        # 目标：相对同星期几基线的偏离比
        with np.errstate(divide="ignore", invalid="ignore"):
            d["target"] = np.where(d["dow_base"] > 0, d["target_level"] / d["dow_base"], np.nan)
        ok_t = d["target"].notna() & (d["dow_base"] > 0)
        # 基线缺失时用同星期几整体中位数兜底
        if (~ok_t).any():
            fallback = d["target_level"].median() / max(d["dow_base"].median(), 1.0)
            d.loc[~ok_t, "target"] = fallback

        self.level_feats = [c for c in F.DAY_FEATS if c in d.columns]
        self.level_model = _fit_lgb(d[self.level_feats], d["target"], LGB_PARAMS, num_round=800)
        self.fit_daily_ratios(d)

        # 训练期的基线（用于残差模型的 base_pred）
        d["level_pred"] = d["dow_base"] * self.level_model.predict(d[self.level_feats])
        m = df15.merge(d[["date", "level_pred"]], on="date", how="inner")
        m["shape"] = F.apply_shape(m, self.prof)
        m["base_pred"] = m["level_pred"] * m["shape"]
        m["resid"] = m["y_base"] / m["base_pred"] - 1.0
        m = F.add_slot_lags(m.sort_values("ts").reset_index(drop=True))

        self.feature_cols = [c for c in F.RESID_FEATS if c in m.columns]
        ok = m["resid"].notna() & m["base_pred"].notna() & m["base_pred"] > 0
        self.resid_model = _fit_lgb(m.loc[ok, self.feature_cols], m.loc[ok, "resid"],
                                    RESID_PARAMS, num_round=600)
        return self

    # -------------------------------------------------- 递归日水平
    def fit_daily_ratios(self, daily_hist: pd.DataFrame):
        """从历史数据估计日最大/最小/中位数相对日均值的稳健比例。

        用于预测期构造 dmax_L1 / dmin_L1 / dmed_L1 等滞后特征；
        若直接用均值近似会造成训练-推理不一致（train-serving skew）。
        """
        d = daily_hist
        med = d["d_mean"].median()
        if not np.isfinite(med) or med <= 0:
            self.daily_ratios = {"max": 1.20, "min": 0.84, "med": 1.00}
            return
        rmax = (d["d_max"] / d["d_mean"]).median()
        rmin = (d["d_min"] / d["d_mean"]).median()
        rmed = (d["d_med"] / d["d_mean"]).median()
        self.daily_ratios = {
            "max": float(np.clip(rmax, 1.05, 1.40)),
            "min": float(np.clip(rmin, 0.70, 0.95)),
            "med": float(np.clip(rmed, 0.98, 1.05)),
        }

    def forecast_daily_levels(self, daily_hist: pd.DataFrame,
                              daily_fut: pd.DataFrame) -> pd.DataFrame:
        """递归预测未来各日负荷水平，并补齐日级滞后特征。

        预测第 k 天时，L1..L364 等滞后特征依次取自：训练期的真实日均值，
        以及前面已预测出的日均值（递归）。
        """
        hist = daily_hist.sort_values("date").reset_index(drop=True).copy()
        fut = daily_fut.sort_values("date").reset_index(drop=True).copy()
        if not hasattr(self, "daily_ratios"):
            self.fit_daily_ratios(hist)
        R = self.daily_ratios

        level_series = hist["d_mean"].to_numpy(dtype=float).tolist()
        max_series = hist["d_max"].to_numpy(dtype=float).tolist()
        min_series = hist["d_min"].to_numpy(dtype=float).tolist()
        med_series = hist["d_med"].to_numpy(dtype=float).tolist()
        dow_all = hist["dow"].astype(int).tolist()
        rest_all = hist["is_rest_day"].astype(int).tolist()

        out_rows = []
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
            # 同星期几基准（排除休息日样本，因果递归）
            tgt_dow = int(row["dow"])
            same = [level_series[j] for j in range(len(dow_all))
                    if dow_all[j] == tgt_dow and rest_all[j] == 0
                    and np.isfinite(level_series[j])]
            row["dow_base"] = float(np.median(same[-8:])) if same else np.nan
            row["dow_base_adj"] = row["dow_base"]
            X = pd.DataFrame([{c: row.get(c, np.nan) for c in self.level_feats}])
            ratio_pred = float(self.level_model.predict(X)[0])
            row["level_ratio_pred"] = ratio_pred
            lp = row["dow_base"] * ratio_pred
            if not np.isfinite(lp) or lp <= 0:
                lp = level_series[-1]
            row["level_pred"] = lp
            level_series.append(lp)
            # 用历史稳健比例构造后续日期所需的极值滞后（消除 train-serving skew）
            max_series.append(lp * R["max"])
            min_series.append(lp * R["min"])
            med_series.append(lp * R["med"])
            dow_all.append(tgt_dow)
            rest_all.append(int(row.get("is_rest_day", 0)))
            out_rows.append(row)
        return pd.DataFrame(out_rows)

    # -------------------------------------------------- 递归预测
    def forecast(self, df15_future: pd.DataFrame, daily_future: pd.DataFrame,
                 hist_values: np.ndarray) -> pd.DataFrame:
        """对未来窗口做递归预测。

        df15_future  : 未来窗口的 15 分钟表（含日历/气象/工单特征）
        daily_future : 未来窗口的日级表（需已含 level_pred 与日级滞后特征）
        hist_values  : 历史潜在负荷序列（时间升序）
        """
        d = daily_future.copy().sort_values("date").reset_index(drop=True)
        if "level_pred" not in d.columns:
            d["level_pred"] = self.level_model.predict(d[self.level_feats])
        m = df15_future.sort_values("ts").reset_index(drop=True).copy()
        m = m.merge(d[["date", "level_pred"]], on="date", how="left")
        m["shape"] = F.apply_shape(m, self.prof)
        m["base_pred"] = m["level_pred"] * m["shape"]

        gen = F.RecursiveSlotFeatures(hist_values)
        m = m.reset_index(drop=True)
        preds, bases = [], []
        for i in range(len(m)):
            gi = len(hist_values) + i
            f = gen.features_at(gi)
            for c, v in f.items():
                m.at[i, c] = v
            rp = float(self.resid_model.predict(m.loc[[i], self.feature_cols])[0])
            m.at[i, "resid_pred"] = rp
            base = float(m.at[i, "base_pred"])
            ypb = base * (1.0 + rp)
            m.at[i, "y_pred_base"] = ypb
            preds.append(ypb)
            bases.append(base)
            # 递归回填：停机时段与训练期一致记为缺失（训练时 y_base 为 NaN）
            gen.push(ypb if m.at[i, "maint"] > 0.05 else np.nan)
        m["y_pred_base"] = preds
        # 检修折减修正
        m["y_pred"] = m["y_pred_base"] * m["maint"]
        m.loc[m["maint"] <= 0.05, "y_pred"] = 0.0
        m["y_pred"] = m["y_pred"].clip(lower=0.0)
        return m

    # -------------------------------------------------- 序列化
    def save(self, path: Path):
        import pickle
        with open(path, "wb") as f:
            pickle.dump({"prof": self.prof, "level": self.level_model,
                         "resid": self.resid_model, "cols": self.feature_cols,
                         "level_feats": self.level_feats}, f)

    @staticmethod
    def load(path: Path):
        import pickle
        with open(path, "rb") as f:
            o = pickle.load(f)
        m = LoadForecaster(o["prof"])
        m.level_model, m.resid_model = o["level"], o["resid"]
        m.feature_cols, m.level_feats = o["cols"], o["level_feats"]
        return m


def _fit_lgb(X, y, params, num_round=600, valid=None):
    import lightgbm as lgb
    dtrain = lgb.Dataset(X, label=y, free_raw_data=False)
    valid_sets, callbacks = None, []
    if valid is not None:
        dvalid = lgb.Dataset(valid[0], label=valid[1], reference=dtrain)
        valid_sets = [dvalid]
        callbacks = [lgb.early_stopping(60, verbose=False)]
    return lgb.train(params, dtrain, num_boost_round=num_round,
                     valid_sets=valid_sets, callbacks=callbacks)


# ================================================================== 日极值模型
class ExtremumForecaster:
    """直接预测日最大/最小负荷与出现时刻的独立模型（与序列法交叉验证）。"""

    def __init__(self):
        self.max_model = self.min_model = None
        self.tmax_model = self.tmin_model = None
        self.cols: list[str] = []

    @staticmethod
    def _make_label(df15: pd.DataFrame) -> pd.DataFrame:
        """按日统计（仅非检修时段）的最大/最小负荷及出现时刻。"""
        clean = df15[(df15["maint"] >= 0.99) & df15["y"].notna()]
        g = clean.groupby("date")
        out = g["y"].agg(y_max="max", y_min="min").reset_index()
        idx_max = g["y"].idxmax()
        idx_min = g["y"].idxmin()
        out["t_max"] = df15.loc[idx_max.values, "ts"].values
        out["t_min"] = df15.loc[idx_min.values, "ts"].values
        out["slot_max"] = out["t_max"].dt.hour * 4 + out["t_max"].dt.minute // 15
        out["slot_min"] = out["t_min"].dt.hour * 4 + out["t_min"].dt.minute // 15
        return out

    def fit(self, df15: pd.DataFrame, daily: pd.DataFrame):
        lab = self._make_label(df15)
        d = daily.merge(lab, on="date", how="inner").sort_values("date").reset_index(drop=True)
        cols = [c for c in F.DAY_FEATS + ["d_mean", "d_max", "d_min", "d_med"] if c in d.columns]
        self.cols = cols
        self.max_model = _fit_lgb(d[cols], d["y_max"], EXTREM_PARAMS, num_round=600)
        self.min_model = _fit_lgb(d[cols], d["y_min"], EXTREM_PARAMS, num_round=600)
        self.tmax_model = _fit_lgb(d[cols], d["slot_max"], EXTREM_PARAMS, num_round=400)
        self.tmin_model = _fit_lgb(d[cols], d["slot_min"], EXTREM_PARAMS, num_round=400)
        return self

    def predict(self, daily: pd.DataFrame) -> pd.DataFrame:
        d = daily.sort_values("date").reset_index(drop=True)
        out = pd.DataFrame({"date": d["date"]})
        out["y_max"] = self.max_model.predict(d[self.cols])
        out["y_min"] = self.min_model.predict(d[self.cols])
        out["slot_max"] = np.clip(self.tmax_model.predict(d[self.cols]), 0, 95)
        out["slot_min"] = np.clip(self.tmin_model.predict(d[self.cols]), 0, 95)
        return out
