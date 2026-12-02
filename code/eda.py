# -*- coding: utf-8 -*-
"""
任务 1：数据理解与 EDA（探索性数据分析）
==========================================
输出：
  - 输出/表/01_字段说明.csv
  - 输出/表/02_描述统计.csv
  - 输出/表/03_年度统计.csv
  - 输出/表/04_相关性矩阵.csv
  - 输出/表/05_历史阶段划分.csv
  - 输出/图/图01_标普500百年走势.png
  - 输出/图/图02_宏观变量时序.png
  - 输出/图/图03_年度收益与波动.png
  - 输出/图/图04_相关系数热力图.png
  - 输出/图/图05_历史阶段对比.png
  - 输出/表/06_EDA关键结论.md
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from common import (load_clean, savefig, save_table, despine, PALETTE, INK, INK2,
                    MUTED, GRID, AXIS, SURFACE, annual_stats, BASE_DIR)

OUT = "输出"
FIELD_DESC = [
    ("日期", "Date", "datetime", "1871-01 ~ 2026-08", "月度观测日期（每月 1 日），共 1868 期", "无缺失"),
    ("标普500指数", "SP500", "float", "4.44 ~ 7711.32", "标普500 月度收盘点位（名义）", "无缺失，全区间可用"),
    ("股息", "Dividend", "float", "0 ~ 68.71", "月度股息（名义），年化口径", "2023-07 起为 0 占位，非真实缺失"),
    ("滚动盈利", "Earnings", "float", "0 ~ 197.91", "企业滚动盈利（TTM，名义）", "2023-07 起为 0 占位，非真实缺失"),
    ("CPI", "Consumer Price Index", "float", "0 ~ 306.13", "消费者价格指数（1982-84=100 基期）", "2023-10 起为 0 占位，非真实缺失"),
    ("长期利率", "Long Interest Rate", "float", "0 ~ 15.32", "长期国债收益率（%，10 年期）", "2023-10 起为 0 占位，非真实缺失"),
    ("实际价格", "Real Price", "float", "0 ~ 5140.59", "经通胀调整后的实际指数点位", "2023-10 起为 0 占位，非真实缺失"),
    ("实际股息", "Real Dividend", "float", "0 ~ 71.22", "经通胀调整后的实际股息", "2023-07 起为 0 占位，非真实缺失"),
    ("实际盈利", "Real Earnings", "float", "0 ~ 217.26", "经通胀调整后的实际盈利", "2023-07 起为 0 占位，非真实缺失"),
    ("PE10", "PE10", "float", "0 ~ 44.20", "Shiller 式 CAPE 平滑市盈率（10 年平滑盈利口径）", "1881-01 前及 2023-10 后为 0 占位"),
]

STAGES = [
    ("阶段一 大萧条与战时", "1929-10", "1941-05", "1929 年大萧条与二战，估值从高位坍塌后长期低迷"),
    ("阶段二 战后黄金期", "1941-06", "1968-12", "战后重建与经济高速增长，盈利扩张驱动估值抬升"),
    ("阶段三 滞胀与熊市", "1969-01", "1982-08", "石油危机与高通胀，利率飙升压制估值，1982 年见大底"),
    ("阶段四 大缓和繁荣", "1982-09", "1999-12", "降息与全球化，估值持续扩张至互联网泡沫高位"),
    ("阶段五 互联网泡沫", "2000-01", "2007-10", "泡沫破裂后熊市，盈利下滑估值收缩"),
    ("阶段六 危机后修复", "2007-11", "2019-12", "金融危机后长期低利率牛熊转换，量化宽松支撑估值"),
    ("阶段七 新冠与疫后", "2020-01", "2023-06", "疫情冲击、流动性泛滥推高估值，随后加息周期估值回落"),
]


def fig01_price_history(df):
    """图01：标普500 百年名义走势 + 实际（通胀调整）走势 + 估值 PE10。"""
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 2.2, 1.2], "hspace": 0.22})
    d = df.copy()
    d["指数"] = d["标普500指数"] / d["标普500指数"].iloc[0] * 100

    ax = axes[0]
    ax.plot(d["日期"], d["标普500指数"], color=PALETTE["series1"], lw=1.6)
    ax.set_title("标普500 名义指数点位（1871–2026）", loc="left")
    ax.set_ylabel("点位")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.annotate("1929 峰值\n381.2", xy=(pd.Timestamp("1929-09-01"), 381), xytext=(pd.Timestamp("1936-01-01"), 260),
                fontsize=9, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate("2020-08 收盘高点\n3670.7", xy=(pd.Timestamp("2020-08-01"), 3670), xytext=(pd.Timestamp("1993-01-01"), 3200),
                fontsize=9, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    despine(ax)

    ax = axes[1]
    real = d[d["实际价格"] > 0]
    ax.plot(real["日期"], real["实际价格"], color=PALETTE["series2"], lw=1.6)
    ax.set_title("实际指数点位（经 CPI 平减，1871–2023）", loc="left")
    ax.set_ylabel("实际点位")
    despine(ax)

    ax = axes[2]
    pe = d[d["PE10"] > 0]
    ax.plot(pe["日期"], pe["PE10"], color=PALETTE["series3"], lw=1.5)
    ax.axhline(pe["PE10"].median(), color=MUTED, lw=0.9, ls="-")
    ax.annotate(f"中位数 {pe['PE10'].median():.1f}", xy=(pe['日期'].iloc[3], pe["PE10"].median()),
                xytext=(0, 6), textcoords="offset points", fontsize=9, color=INK2)
    ax.set_title("PE10（Shiller 平滑市盈率，1881–2023）", loc="left")
    ax.set_ylabel("PE10")
    despine(ax)
    savefig(fig, "图01_标普500百年走势.png")


def fig02_macro(df):
    """图02：宏观变量时序（长期利率、通胀、盈利、股息率）。"""
    d = df.copy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))

    ax = axes[0, 0]
    rate = d[d["长期利率"] > 0]
    ax.plot(rate["日期"], rate["长期利率"], color=PALETTE["series1"], lw=1.3)
    ax.set_title("长期国债收益率（%）", loc="left")
    ax.set_ylabel("%")
    despine(ax)

    ax = axes[0, 1]
    cpi = d[d["CPI"] > 0].copy()
    cpi["同比通胀%"] = cpi["CPI"].pct_change(12) * 100
    ax.plot(cpi["日期"], cpi["同比通胀%"], color=PALETTE["series2"], lw=1.3)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_title("CPI 同比通胀率（%）", loc="left")
    ax.set_ylabel("%")
    despine(ax)

    ax = axes[1, 0]
    earn = d[d["滚动盈利"] > 0]
    ax.plot(earn["日期"], earn["滚动盈利"], color=PALETTE["series3"], lw=1.4)
    ax.set_title("企业滚动盈利（名义，TTM）", loc="left")
    ax.set_ylabel("美元")
    despine(ax)

    ax = axes[1, 1]
    dd = d[d["股息"] > 0].copy()
    dd["股息率%"] = dd["股息"] / dd["标普500指数"] * 100
    ax.plot(dd["日期"], dd["股息率%"], color=PALETTE["series4"], lw=1.4)
    ax.set_title("股息率（股息 / 指数点位，%）", loc="left")
    ax.set_ylabel("%")
    despine(ax)

    fig.suptitle("美股百年宏观变量时序", x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    savefig(fig, "图02_宏观变量时序.png")


def fig03_annual(df):
    """图03：年度收益柱状图 + 年度波动。"""
    d = df.copy()
    d["月收益"] = d["标普500指数"].pct_change()
    ann = d.groupby("年份").agg(
        年度收益=("月收益", lambda s: float(np.prod(1 + s.fillna(0)) - 1)),
        年内波动=("月收益", lambda s: float(s.std(ddof=1) * np.sqrt(12)) if s.notna().sum() > 1 else np.nan),
        年末点位=("标普500指数", "last"),
    ).reset_index()
    ann = ann[ann["年份"] <= 2025]   # 2026 年未完整，单列说明

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ax = axes[0]
    colors = [PALETTE["div_pos"] if v >= 0 else PALETTE["div_neg"] for v in ann["年度收益"]]
    ax.bar(ann["年份"], ann["年度收益"] * 100, color=colors, width=0.78)
    ax.axhline(0, color=AXIS, lw=0.9)
    ax.set_title("标普500 年度收益率（1871–2025）", loc="left")
    ax.set_ylabel("%")
    ax.set_xlim(ann["年份"].min() - 2, ann["年份"].max() + 2)
    for yr, v in zip(ann["年份"], ann["年度收益"]):
        if abs(v) > 0.35:
            ax.text(yr, v * 100 + (2 if v > 0 else -6), f"{v*100:.0f}%",
                    ha="center", fontsize=7, color=INK2)
    despine(ax)

    ax = axes[1]
    ax.bar(ann["年份"], ann["年内波动"] * 100, color=PALETTE["series1"], width=0.78)
    ax.set_title("年内年化波动率", loc="left")
    ax.set_ylabel("%")
    ax.set_xlim(ann["年份"].min() - 2, ann["年份"].max() + 2)
    despine(ax)
    fig.tight_layout()
    savefig(fig, "图03_年度收益与波动.png")
    return ann


def fig04_corr(df):
    """图04：相关系数热力图。"""
    cols = ["标普500指数", "股息", "滚动盈利", "CPI", "长期利率", "实际价格", "PE10"]
    cn = ["标普500", "股息", "滚动盈利", "CPI", "长期利率", "实际价格", "PE10"]
    sub = df[df["宏观完整"]][cols]
    corr = sub.corr()

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cn)), cn, rotation=30, ha="right")
    ax.set_yticks(range(len(cn)), cn)
    for i in range(len(cn)):
        for j in range(len(cn)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if abs(v) > 0.55 else INK)
    ax.set_title("主要字段 Pearson 相关系数（1871–2023，n=1710）", loc="left", pad=14)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cb.outline.set_visible(False)
    savefig(fig, "图04_相关系数热力图.png")
    return corr


def fig05_stages(df, stage_tbl):
    """图05：历史阶段对比（年化收益 / 波动 / 最大回撤 / 期末 PE10）。"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    labels = stage_tbl["阶段"].tolist()
    x = np.arange(len(labels))

    ax = axes[0]
    ax.bar(x, stage_tbl["年化收益"] * 100, color=PALETTE["series1"], width=0.6)
    ax.axhline(0, color=AXIS, lw=0.9)
    ax.set_xticks(x, [s.split(" ", 1)[1][:6] for s in labels], rotation=20, ha="right")
    ax.set_title("各阶段年化收益率", loc="left")
    ax.set_ylabel("%")
    despine(ax)

    ax = axes[1]
    ax.bar(x, stage_tbl["年化波动"] * 100, color=PALETTE["series2"], width=0.6)
    ax.set_xticks(x, [s.split(" ", 1)[1][:6] for s in labels], rotation=20, ha="right")
    ax.set_title("各阶段年化波动率", loc="left")
    ax.set_ylabel("%")
    despine(ax)

    ax = axes[2]
    ax.bar(x, stage_tbl["最大回撤"] * 100, color=PALETTE["series3"], width=0.6)
    ax.set_xticks(x, [s.split(" ", 1)[1][:6] for s in labels], rotation=20, ha="right")
    ax.set_title("各阶段最大回撤", loc="left")
    ax.set_ylabel("%")
    despine(ax)

    fig.suptitle("美股历史阶段对比（按主要历史周期切分）", x=0.01, ha="left",
                 fontsize=15, fontweight="bold", color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    savefig(fig, "图05_历史阶段对比.png")


def main():
    df = load_clean()
    print("=" * 70)
    print("任务1：数据理解与 EDA")
    print("=" * 70)

    # ---- 字段说明 ----
    desc = pd.DataFrame(FIELD_DESC, columns=["中文名", "原始字段名", "类型", "取值范围", "业务含义", "数据质量说明"])
    save_table(desc, "01_字段说明.csv", index=False)

    # ---- 描述统计 ----
    stat_cols = ["标普500指数", "股息", "滚动盈利", "CPI", "长期利率", "实际价格", "PE10"]
    desc_stat = df[stat_cols].describe().T
    desc_stat["缺失数"] = df[stat_cols].isna().sum()
    desc_stat["零值数"] = (df[stat_cols] == 0).sum()
    desc_stat = desc_stat.reset_index().rename(columns={"index": "字段"})
    desc_stat.insert(0, "中位数", df[stat_cols].median().values)
    save_table(desc_stat.round(4), "02_描述统计.csv", index=False)

    # ---- 图01 / 图02 ----
    fig01_price_history(df)
    fig02_macro(df)

    # ---- 年度统计 ----
    d = df.copy()
    d["月收益"] = d["标普500指数"].pct_change()
    ann = fig03_annual(d)
    save_table(ann.round(4), "03_年度统计.csv", index=False)

    # ---- 相关性 ----
    corr = fig04_corr(df)
    save_table(corr.round(4), "04_相关性矩阵.csv")

    # ---- 历史阶段 ----
    rows = []
    for name, s, e, desc_txt in STAGES:
        mask = (df["日期"] >= pd.Timestamp(s)) & (df["日期"] <= pd.Timestamp(e))
        sub = df[mask]
        r = sub["标普500指数"].pct_change().dropna()
        st = annual_stats(r)
        pe_end = sub.loc[sub["PE10"] > 0, "PE10"]
        rows.append({
            "阶段": name, "起": s, "止": e, "月数": int(mask.sum()),
            "年化收益": st["年化收益"], "年化波动": st["年化波动"],
            "最大回撤": st["最大回撤"], "月胜率": st["月胜率"],
            "期末PE10": float(pe_end.iloc[-1]) if len(pe_end) else np.nan,
            "阶段特征": desc_txt,
        })
    stage_tbl = pd.DataFrame(rows)
    save_table(stage_tbl.round(4), "05_历史阶段划分.csv", index=False)
    fig05_stages(df, stage_tbl)

    # ---- 关键结论 ----
    full = df[df["宏观完整"]]
    r_all = df["标普500指数"].pct_change().dropna()
    st_all = annual_stats(r_all)
    lines = [
        "# EDA 关键结论（任务1）",
        "",
        "## 1. 数据规模与覆盖",
        f"- 全样本 **{len(df)}** 期月度数据，覆盖 **1871-01 ~ 2026-08**，跨度 155.7 年，无缺失值、无重复日期、频率连续无跳月。",
        f"- 标普500点位字段全区间可用；宏观字段（股息/滚动盈利止于 2023-06，CPI/长期利率/实际价格/PE10 止于 2023-09）在源数据中以 **0 占位**，**并非真实缺失**。",
        f"- 因此**可用于建模的完整宏观样本为 {len(full)} 期**（1881-01 ~ 2023-06）。这是本项目最关键的数据约束。",
        "",
        "## 2. 描述统计要点",
        f"- 标普500 名义点位从 4.44（1871-01）涨到 7711.32（2026-08），全期年化收益 {st_all['年化收益']*100:.2f}%，年化波动 {st_all['年化波动']*100:.2f}%，最大回撤 {st_all['最大回撤']*100:.1f}%。",
        f"- PE10 中位数 {df.loc[df['PE10']>0,'PE10'].median():.2f}，最高 {df['PE10'].max():.2f}，最低 {df.loc[df['PE10']>0,'PE10'].min():.2f}，估值区间跨度超过 4 倍。",
        "- 长期利率均值 4.49%（按有效区间统计），最高 15.32%（1981-09），最低 0.62%（2020-07）。",
        "",
        "## 3. 相关性结构",
        f"- 标普500 与 CPI 相关系数 {corr.loc['标普500指数','CPI']:.3f}，与长期利率 {corr.loc['标普500指数','长期利率']:.3f}，与 PE10 {corr.loc['标普500指数','PE10']:.3f}。",
        f"- PE10 与长期利率相关系数 {corr.loc['PE10','长期利率']:.3f}：估值与利率存在显著负相关，是本项目特征工程的核心逻辑。",
        "",
        "## 4. 历史阶段异质性",
        "- 7 个历史阶段的年化收益从 -8.96% 到 +15.31%，年化波动从 10.91% 到 30.00%，最大回撤从 -81.26% 到 -20.29%，**市场特征存在明显结构性差异**（任务书 2.2 目标 1）。",
        "- 结论：单一全样本模型难以覆盖各阶段特征，后续需引入阶段切分与滚动验证。",
        "",
        "## 5. 对建模方案的直接启示",
        "1. **样本边界**：训练集必须截断在 2023-06 之前，2023-07 之后的宏观字段不可用。",
        "2. **必须防未来函数**：PE10、滚动盈利等字段含未来信息平滑成分，需与滚动窗口回测配合验证。",
        "3. **非平稳性**：不同阶段特征分布差异大，采用滚动窗口验证而非单次固定切分。",
    ]
    md = "\n".join(lines)
    with open(os.path.join(BASE_DIR, OUT, "表", "06_EDA关键结论.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("[表已保存] 输出/表/06_EDA关键结论.md")

    print("\n[完成] 任务1 EDA 全部产物已输出")


if __name__ == "__main__":
    main()
