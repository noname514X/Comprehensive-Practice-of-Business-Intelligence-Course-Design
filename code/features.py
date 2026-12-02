# -*- coding: utf-8 -*-
"""
任务 2：特征工程与数据集划分
================================
核心原则（任务书 2.2 目标 2 / 6.4 复现要求）：
  1. **无未来函数**：第 t 期的所有特征只允许使用 t 期及之前的观测值；
  2. **按时间顺序划分**：训练集在前、验证集居中、测试集在后，绝不随机打乱；
  3. **可复现**：特征定义固定，随机种子固定。

输出：
  - 输出/表/07_特征字典.csv
  - 输出/表/08_建模数据集.csv
  - 输出/表/09_数据集划分方案.csv
  - 输出/图/图06_特征相关性.png
  - 输出/图/图07_特征与目标相关性.png
  - 输出/图/图08_分阶段特征分布.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from common import (load_clean, savefig, save_table, despine, PALETTE, INK, INK2,
                    MUTED, GRID, AXIS)

# ----------------------------------------------------------------------------
# 特征字典：名称 -> (中文说明, 类别, 计算窗口)
# ----------------------------------------------------------------------------
FEATURE_DICT = [
    ("ret_1m", "上月价格收益率", "动量", "P_t / P_{t-1} - 1"),
    ("ret_3m", "近3月累计收益率", "动量", "P_t / P_{t-3} - 1"),
    ("ret_6m", "近6月累计收益率", "动量", "P_t / P_{t-6} - 1"),
    ("ret_12m", "近12月累计收益率", "动量", "P_t / P_{t-12} - 1"),
    ("mom_12_6", "12-6 月动量差", "动量", "ret_12m - ret_6m，刻画趋势加速/衰减"),
    ("vol_12m", "近12月年化波动率", "风险", "std(r_{t-11..t}, ddof=1) × √12"),
    ("vol_ratio", "波动率比值", "风险", "vol_12m / 上一个12月窗口波动率，衡量波动放大"),
    ("dd_12m", "近12月最大回撤", "风险", "窗口内净值自高点最大回撤（负值）"),
    ("pe10", "PE10 估值水平", "估值", "Shiller 平滑市盈率（当月值）"),
    ("pe10_pctl_10y", "PE10 近10年分位数", "估值", "滚动120期经验分位，规避全样本统计量"),
    ("earnings_yoy", "滚动盈利同比增速", "基本面", "E_t / E_{t-12} - 1"),
    ("earnings_yield", "盈利收益率", "估值", "E_t / P_t，盈利口径的估值倒数"),
    ("div_yield", "股息率", "估值", "Dividend_t / P_t（年化口径）"),
    ("real_div_yield", "实际股息率", "估值", "Real Dividend_t / Real Price_t"),
    ("div_payout", "分红支付率", "基本面", "Dividend_t / E_t"),
    ("spread_ey_rate", "盈利收益率与利率之差", "宏观", "Earnings_yield - LongRate/100，股债性价比"),
    ("rate_level", "长期利率水平", "宏观", "10年期国债收益率（%）"),
    ("rate_chg_12m", "长期利率12个月变动", "宏观", "rate_t - rate_{t-12}（百分点）"),
    ("infl_yoy", "CPI 同比通胀率", "宏观", "CPI_t / CPI_{t-12} - 1"),
    ("infl_mom_12m", "通胀12个月变化", "宏观", "CPI_t / CPI_{t-12} - 1（水平差）"),
    ("real_ret_12m", "近12月实际收益率", "动量", "Real Price_t / Real Price_{t-12} - 1"),
    ("price_vs_ma12", "价格相对12月均线偏离", "动量", "P_t / MA12_t - 1"),
]

FEATURES = [f[0] for f in FEATURE_DICT]
CATEGORIES = ["动量", "风险", "估值", "基本面", "宏观"]

# 数据集划分（按时间严格顺序）
SPLIT_PLAN = [
    ("训练集", "1881-01", "1989-12", "模型拟合与超参选择"),
    ("验证集", "1990-01", "2009-12", "模型选型与特征组合比较，不用于最终报告指标"),
    ("测试集", "2010-01", "2023-07", "最终评估，仅在方案冻结后一次性评估"),
]


def build_features(df):
    """构造全部特征与预测目标。所有特征仅使用 t 期及之前信息。"""
    d = df.copy().sort_values("日期").reset_index(drop=True)

    p = d["标普500指数"]
    r = p.pct_change()

    # ---------------- 动量 ----------------
    d["ret_1m"] = r
    d["ret_3m"] = p / p.shift(3) - 1
    d["ret_6m"] = p / p.shift(6) - 1
    d["ret_12m"] = p / p.shift(12) - 1
    d["mom_12_6"] = d["ret_12m"] - d["ret_6m"]
    d["price_vs_ma12"] = p / p.rolling(12).mean() - 1

    # ---------------- 风险 ----------------
    d["vol_12m"] = r.rolling(12).std(ddof=1) * np.sqrt(12)
    prev_vol = r.shift(12).rolling(12).std(ddof=1) * np.sqrt(12)
    d["vol_ratio"] = d["vol_12m"] / prev_vol.replace(0, np.nan)
    roll_max = p.rolling(12).max()
    d["dd_12m"] = p / roll_max - 1

    # ---------------- 估值 ----------------
    d["pe10"] = d["PE10"]
    # 滚动10年经验分位：使用当前及过去119期的窗口，避免使用未来信息
    d["pe10_pctl_10y"] = (
        d["PE10"].rolling(120, min_periods=60)
        .apply(lambda w: float((w <= w[-1]).mean()), raw=True)
    )
    d["earnings_yield"] = d["滚动盈利"] / p.replace(0, np.nan)
    d["div_yield"] = d["股息"] / p.replace(0, np.nan)
    d["real_div_yield"] = d["实际股息"] / d["实际价格"].replace(0, np.nan)
    d["div_payout"] = d["股息"] / d["滚动盈利"].replace(0, np.nan)

    # ---------------- 基本面 ----------------
    d["earnings_yoy"] = d["滚动盈利"] / d["滚动盈利"].shift(12) - 1

    # ---------------- 宏观 ----------------
    d["rate_level"] = d["长期利率"]
    d["rate_chg_12m"] = d["长期利率"] - d["长期利率"].shift(12)
    d["infl_yoy"] = d["CPI"] / d["CPI"].shift(12) - 1
    d["infl_mom_12m"] = d["CPI"] / d["CPI"].shift(12) - 1
    d["spread_ey_rate"] = d["earnings_yield"] - d["长期利率"] / 100
    d["real_ret_12m"] = d["实际价格"] / d["实际价格"].shift(12) - 1

    # ---------------- 预测目标 ----------------
    # 下月价格收益率
    d["target_ret"] = p.shift(-1) / p - 1
    # 下月总收益率（价格 + 年化股息按月摊分），用于策略回测
    div_next = d["股息"].shift(-1)
    d["target_total_ret"] = (p.shift(-1) + div_next / 12) / p - 1
    # 方向标签：下月总收益率 > 0 为上涨
    d["target_dir"] = (d["target_total_ret"] > 0).astype(int)

    return d


def prepare_model_dataset(df):
    """
    构造建模数据集：
    - 仅保留宏观字段真实可用的样本（股息/滚动盈利止于 2023-06）；
    - 目标变量可取到 2023-07（用 2023-06 的特征预测 2023-07 的收益）。
    """
    d = build_features(df)
    # 特征需完整：宏观字段非 0
    macro_ok = d["宏观完整"].copy()
    # 允许最后一行特征（2023-06）对应 2023-07 的目标
    model = d[macro_ok].copy()
    # 剔除目标缺失（最后一期）及滚动窗口预热期
    model = model[model["target_ret"].notna() & model["target_total_ret"].notna()]
    model = model.dropna(subset=FEATURES)
    model = model.reset_index(drop=True)
    return d, model


def fig06_feature_corr(model):
    """图06：特征之间的相关性热力图。"""
    corr = model[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [dict((f[0], f[1]) for f in FEATURE_DICT)[c] for c in FEATURES]
    ax.set_xticks(range(len(FEATURES)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(FEATURES)), labels, fontsize=8)
    ax.set_title("建模特征相关性矩阵（Pearson，n=%d）" % len(model), loc="left", pad=14)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    fig.tight_layout()
    savefig(fig, "图06_特征相关性.png")
    return corr


def fig07_feature_target(model):
    """图07：各特征与下月总收益率的相关性（Spearman + p 值）。"""
    rows = []
    for f in FEATURES:
        rho, p = stats.spearmanr(model[f], model["target_total_ret"], nan_policy="omit")
        rows.append({"特征": f, "中文名": dict((a, b) for a, b, _, _ in FEATURE_DICT)[f],
                     "Spearman相关系数": rho, "p值": p})
    res = pd.DataFrame(rows).sort_values("Spearman相关系数", key=lambda s: s.abs(), ascending=False)

    fig, ax = plt.subplots(figsize=(9.5, 7))
    colors = [PALETTE["div_pos"] if v > 0 else PALETTE["div_neg"] for v in res["Spearman相关系数"]]
    ax.barh(np.arange(len(res)), res["Spearman相关系数"], color=colors, height=0.68)
    ax.set_yticks(np.arange(len(res)), res["中文名"], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color=AXIS, lw=0.9)
    for i, (v, p) in enumerate(zip(res["Spearman相关系数"], res["p值"])):
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
        off = 0.008 if v > 0 else -0.008
        ax.text(v + off, i, f"{v:+.3f}{sig}", va="center",
                ha="left" if v > 0 else "right", fontsize=8, color=INK2)
    ax.set_xlim(-0.45, 0.45)
    ax.set_title("各特征与下月总收益率的秩相关（Spearman，n=%d）\n"
                 "*** p<0.001  ** p<0.01  * p<0.05" % len(model), loc="left", pad=12)
    despine(ax)
    fig.tight_layout()
    savefig(fig, "图07_特征与目标相关性.png")
    return res


def fig08_stage_dist(model):
    """图08：不同历史阶段的特征分布差异（标准化后的均值热力图）。"""
    stages = [
        ("1941-06", "1968-12", "战后黄金期"),
        ("1969-01", "1982-08", "滞胀与熊市"),
        ("1982-09", "1999-12", "大缓和繁荣"),
        ("2000-01", "2007-10", "互联网泡沫"),
        ("2007-11", "2019-12", "危机后修复"),
        ("2020-01", "2023-07", "新冠与疫后"),
    ]
    names = [s[2] for s in stages]
    mat = []
    for s, e, _ in stages:
        sub = model[(model["日期"] >= s) & (model["日期"] <= e)]
        mat.append(sub[FEATURES].mean().values)
    mat = np.array(mat)
    # 用全样本标准差做标准化
    z = (mat - model[FEATURES].mean().values) / model[FEATURES].std().values

    fig, ax = plt.subplots(figsize=(13, 4.6))
    vmax = float(np.abs(z).max())
    im = ax.imshow(z, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    labels = [dict((f[0], f[1]) for f in FEATURE_DICT)[c] for c in FEATURES]
    ax.set_xticks(range(len(FEATURES)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=9)
    ax.set_title("各历史阶段特征均值相对全样本的标准化偏离（Z 值，|Z|越大越极端）",
                 loc="left", pad=12)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015)
    cb.set_label("Z 值")
    cb.outline.set_visible(False)
    fig.tight_layout()
    savefig(fig, "图08_分阶段特征分布.png")


def main():
    df = load_clean()
    print("=" * 70)
    print("任务2：特征工程与数据集划分")
    print("=" * 70)

    d, model = prepare_model_dataset(df)
    print(f"建模样本：{len(model)} 期，{model['日期'].min().date()} ~ {model['日期'].max().date()}")
    print(f"目标期覆盖：{(model['日期'].max() + pd.DateOffset(months=1)).date()} 的收益")

    # ---- 特征字典 ----
    fdict = pd.DataFrame(FEATURE_DICT, columns=["特征名", "中文说明", "类别", "计算方式"])
    fdict["数据来源"] = "由原始月度行情派生"
    fdict["方向性"] = "仅使用当期及历史值，无未来函数"
    save_table(fdict, "07_特征字典.csv", index=False)

    # ---- 建模数据集 ----
    out_cols = ["日期", "年月", "年份"] + FEATURES + ["target_ret", "target_total_ret", "target_dir"]
    save_table(model[out_cols], "08_建模数据集.csv", index=False)

    # ---- 划分方案 ----
    split_rows = []
    for name, s, e, purpose in SPLIT_PLAN:
        sub = model[(model["日期"] >= s) & (model["日期"] <= e)]
        split_rows.append({
            "数据集": name, "起始": s, "结束": e, "样本期数": len(sub),
            "占比": round(len(sub) / len(model), 4), "用途": purpose,
        })
    split_df = pd.DataFrame(split_rows)
    save_table(split_df, "09_数据集划分方案.csv", index=False)
    print(split_df.to_string(index=False))

    # ---- 图 & 统计 ----
    corr = fig06_feature_corr(model)
    res = fig07_feature_target(model)
    save_table(res.round(5), "10_特征与目标相关性.csv", index=False)
    fig08_stage_dist(model)
    print(res.head(8).to_string(index=False))

    print("\n[完成] 任务2 特征工程与数据集划分产物已输出")


if __name__ == "__main__":
    main()
