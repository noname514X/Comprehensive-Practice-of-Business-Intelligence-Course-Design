# -*- coding: utf-8 -*-
"""结果可视化：回测对比、误差分布、按小时误差、10 天预测曲线。

输出到 analysis/figures/：
    fig_backtest_overview.png   历史 vs 回测预测对比（逐日曲线 + 总体曲线）
    fig_error_analysis.png      误差分布直方图 + 按小时 MAPE + 误差 vs 负荷水平
    fig_forecast_10d.png        未来 10 天预测曲线 + 日极值 + 检修标注
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "src"))

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Songti SC",
                                   "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"

FIG = ROOT / "analysis" / "figures"
RES = ROOT / "analysis" / "results"
FIG.mkdir(parents=True, exist_ok=True)

C_TRUTH = "#1f3b73"
C_PRED = "#e8590c"
C_BASE = "#8aa0c8"
C_GRID = "#d9dee7"


def _style(ax):
    ax.grid(True, color=C_GRID, lw=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9aa4b2")


# ================================================================== 图 1
def fig_backtest_overview():
    p = pd.read_csv(RES / "backtest_predictions_final.csv",
                    parse_dates=["ts", "date"]).drop_duplicates("ts", keep="last")
    m = pd.read_csv(RES / "backtest_metrics_final.csv")

    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 1, 1.15], hspace=0.55,
                          wspace=0.16)

    # ---- (a)(b) 两个代表性切点：常规切点 + 最难切点
    worst = m.loc[m["MAPE_clean"].idxmax(), "cut"]
    picks = [("2021-08-10", "常规切点 2021-08-10（清洗后 MAPE %.2f%%）" % _mp(m, "2021-08-10")),
             (worst, "最难切点 %s（清洗后 MAPE %.2f%%）" % (worst, _mp(m, worst)))]
    for j, (cut, title) in enumerate(picks):
        ax = fig.add_subplot(gs[0, j])
        d = p[(p.ts >= cut) & (p.ts < pd.Timestamp(cut) + pd.Timedelta(days=10))]
        ax.plot(d["ts"], d["y_true"], color=C_TRUTH, lw=1.3, label="实际负荷")
        ax.plot(d["ts"], d["y_pred"], color=C_PRED, lw=1.1, ls="--", label="模型预测")
        ax.axvline(pd.Timestamp(cut), color="#9aa4b2", lw=1, ls=":")
        ax.set_title(f"{title}\n训练截止 {cut}，向前递归预测 10 天",
                     fontsize=10.5, fontweight="bold", loc="left")
        ax.set_ylabel("总有功功率 (kW)")
        ax.legend(frameon=False, ncol=2, loc="lower left", fontsize=8.5)
        ax.locator_params(axis="x", nbins=6)
        for lb in ax.get_xticklabels():
            lb.set_rotation(20)
            lb.set_ha("right")
            lb.set_fontsize(7.5)
        _style(ax)

    # ---- (c) 全部 8 个切点的逐日曲线汇总
    ax2 = fig.add_subplot(gs[1, :])
    for cut in m["cut"]:
        d = p[(p.ts >= cut) & (p.ts < pd.Timestamp(cut) + pd.Timedelta(days=10))]
        d = d.groupby(d.ts.dt.date)["y_true"].mean()
        ax2.plot(range(len(d)), d.values, marker="o", ms=3, lw=1.1,
                 label=f"切点 {cut[5:]}")
    ax2.set_title("各切点未来 10 天的实际日均负荷（历史实况）", fontsize=11,
                   fontweight="bold", loc="left")
    ax2.set_xlabel("预测窗内第 n 天")
    ax2.set_ylabel("日均负荷 (kW)")
    ax2.legend(frameon=False, ncol=4, fontsize=7.5, loc="upper center",
               bbox_to_anchor=(0.5, -0.28))
    _style(ax2)

    # ---- (d) 逐切点 MAPE 柱状图
    ax3 = fig.add_subplot(gs[2, :])
    xx = np.arange(len(m))
    ax3.bar(xx - 0.2, m["MAPE"], 0.4, label="原始口径 MAPE", color=C_BASE)
    ax3.bar(xx + 0.2, m["MAPE_clean"], 0.4, label="剔除采集异常后 MAPE", color=C_PRED)
    for i, (a, b) in enumerate(zip(m["MAPE"], m["MAPE_clean"])):
        ax3.text(i - 0.2, a + 0.3, "%.2f" % a, ha="center", fontsize=7.5)
        ax3.text(i + 0.2, b + 0.3, "%.2f" % b, ha="center", fontsize=7.5)
    ax3.set_xticks(xx)
    ax3.set_xticklabels(m["cut"], rotation=20, ha="right", fontsize=8.5)
    ax3.set_ylabel("MAPE (%)")
    ax3.set_title("8 个切点的 10 天预测 MAPE（均值 %.2f%%，R² %.3f）"
                  % (m["MAPE_clean"].mean(), m["R2_clean"].mean()),
                  fontsize=11, fontweight="bold", loc="left")
    ax3.legend(frameon=False, fontsize=8.5)
    _style(ax3)

    fig.suptitle("中短期电力负荷预测 —— 回测精度总览", fontsize=14,
                 fontweight="bold", x=0.012, ha="left", y=1.0)
    fig.savefig(FIG / "fig_backtest_overview.png")
    plt.close(fig)
    print("-> fig_backtest_overview.png")


def _mp(m, cut):
    return float(m.loc[m["cut"] == cut, "MAPE_clean"].iloc[0])


# ================================================================== 图 2
def fig_error_analysis():
    import features as F
    p = pd.read_csv(RES / "backtest_predictions_final.csv",
                    parse_dates=["ts", "date"]).drop_duplicates("ts", keep="last")
    # 与回测指标口径一致：剔除检修停机点（真值为 0）与采集异常点
    p["maint"] = p["maint_x"]
    p["y"] = p["y_true"]
    p = F.clean_outliers(p)
    p = p[(p["is_anomaly"] == 0) & (p["y_true"] > 0)].copy()
    p["err"] = p["y_pred"] - p["y_true"]
    p["ape"] = p["err"].abs() / p["y_true"] * 100

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # (a) 误差分布
    ax = axes[0]
    ax.hist(p["err"] / 1000, bins=80, color=C_PRED, alpha=0.85, edgecolor="none")
    ax.axvline(0, color=C_TRUTH, lw=1.4)
    ax.axvline(p["err"].mean() / 1000, color="#c92a2a", lw=1.4, ls="--",
               label="均值 %.2f MW" % (p["err"].mean() / 1000))
    ax.set_xlabel("预测误差 (MW)")
    ax.set_ylabel("样本数")
    ax.set_title("误差分布（均值 %.2f MW，中位绝对误差 %.2f MW，n=%d）"
                 % (p["err"].mean() / 1000, p["err"].abs().median() / 1000, len(p)),
                 fontsize=11, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)

    # (b) 按小时的 MAPE
    ax = axes[1]
    byh = p.groupby(p["ts"].dt.hour)["ape"].agg(["mean", "median", "size"])
    bars = ax.bar(byh.index, byh["mean"], color=C_TRUTH, alpha=0.9, width=0.75)
    ax.plot(byh.index, byh["median"], color=C_PRED, lw=1.8, marker="o", ms=3.5,
            label="中位数")
    ax.set_xlabel("小时")
    ax.set_ylabel("MAPE (%)")
    ax.set_title("按小时 MAPE（最高：%d 时 %.2f%%）"
                 % (byh["mean"].idxmax(), byh["mean"].max()),
                 fontsize=11, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)

    # (c) 误差 vs 负荷水平
    ax = axes[2]
    ax.scatter(p["y_true"] / 1000, p["ape"], s=7, alpha=0.28,
               color=C_TRUTH, edgecolors="none")
    bins = pd.qcut(p["y_true"], 12, duplicates="drop")
    med = p.groupby(bins, observed=True)["ape"].median()
    mids = [float(c.mid) for c in med.index]
    ax.plot(np.array(mids) / 1000, med.values, color=C_PRED,
            lw=2, marker="o", ms=4, label="中位 APE")
    ax.set_xlabel("实际负荷 (MW)")
    ax.set_ylabel("绝对百分比误差 (%)")
    ax.set_title("误差随负荷水平的变化（低负荷段相对误差更大）",
                 fontsize=11, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)

    fig.suptitle("中短期电力负荷预测 —— 误差分析（8 切点回测，已剔除检修停机点与采集异常点）",
                 fontsize=14, fontweight="bold", x=0.008, ha="left", y=1.04)
    fig.savefig(FIG / "fig_error_analysis.png")
    plt.close(fig)
    print("-> fig_error_analysis.png")


# ================================================================== 图 3
def _fc_curve_axes(ax, fc):
    """(a) 10 天 15 分钟曲线（逐日叠加）。"""
    import matplotlib.dates as mdates
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, fc["date"].nunique()))
    for i, (d, g) in enumerate(fc.groupby("date")):
        ax.plot(g["ts"], g["y_pred"] / 1000, lw=1.3, color=colors[i],
                label=d.strftime("%m-%d %a"))
    ax.set_ylabel("预测负荷 (MW)", fontsize=8.5)
    ax.set_title("未来 10 天 15 分钟粒度负荷预测（叠加逐日曲线；竖直缺口为检修停机时段）",
                 fontsize=9.5, fontweight="bold", loc="left")
    ax.legend(frameon=False, ncol=5, fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    _style(ax)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.tick_params(axis="x", rotation=20)
    # 检修标注
    m = fc[fc["is_maint"] == 1]
    if len(m):
        ax.axvspan(m["ts"].min(), m["ts"].max(), color="#c92a2a", alpha=0.06)


def _fc_extremes_axes(ax, ext):
    """(b) 日极值区间。"""
    import matplotlib.dates as mdates
    ax.fill_between(ext["date"], ext["series_min"] / 1000, ext["series_max"] / 1000,
                     color=C_BASE, alpha=0.45, label="日内预测区间")
    ax.plot(ext["date"], ext["series_max"] / 1000, color=C_PRED, marker="o",
            ms=4, lw=1.4, label="日最大负荷")
    ax.plot(ext["date"], ext["series_min"] / 1000, color=C_TRUTH, marker="s",
            ms=4, lw=1.4, label="日最小负荷")
    ax.plot(ext["date"], ext["model_max"] / 1000, color=C_PRED, ls="--", lw=1.1,
            marker="^", ms=4, label="极值模型 日最大")
    ax.plot(ext["date"], ext["model_min"] / 1000, color=C_TRUTH, ls="--", lw=1.1,
            marker="v", ms=4, label="极值模型 日最小")
    ax.set_ylabel("负荷 (MW)", fontsize=8.5)
    ax.set_title("每日最大 / 最小负荷（序列法 vs 独立极值模型）",
                 fontsize=9.5, fontweight="bold", loc="left")
    ax.legend(frameon=False, ncol=2, fontsize=6.8, loc="upper center",
              bbox_to_anchor=(0.5, -0.30))
    _style(ax)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.tick_params(axis="x", rotation=35)


def _fc_time_axes(ax, ext):
    """(c) 日极值出现时刻。"""
    import matplotlib.dates as mdates
    ext = ext.copy()
    ext["_d"] = mdates.date2num(ext["date"].to_numpy())
    for _, row in ext.iterrows():
        tmax = pd.Timestamp(row["series_max_time"])
        tmin = pd.Timestamp(row["series_min_time"])
        ymax = tmax.hour * 60 + tmax.minute
        ymin = tmin.hour * 60 + tmin.minute
        ax.plot([row["_d"], row["_d"]], [ymin, ymax], color="#9aa4b2", lw=1.3,
                alpha=0.7, zorder=1)
        ax.scatter(row["_d"], ymax, color=C_PRED, s=42, zorder=3,
                   marker="o", label="日最大负荷出现时刻" if _ == 0 else None)
        ax.scatter(row["_d"], ymin, color=C_TRUTH, s=42, zorder=3,
                   marker="s", label="日最小负荷出现时刻" if _ == 0 else None)
    ax.set_xlim(ext["_d"].min() - 0.4, ext["_d"].max() + 0.4)
    ax.set_ylim(-20, 1440)
    ax.set_yticks(list(range(0, 1441, 240)))
    ax.set_yticklabels(["%02d:00" % h for h in range(0, 25, 4)], fontsize=7)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_ylabel("出现时刻", fontsize=8.5)
    ax.set_title("日最大 / 最小负荷出现时刻（序列法）", fontsize=9.5,
                 fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=6.8, loc="upper center",
              bbox_to_anchor=(0.5, -0.30))
    ax.tick_params(axis="x", rotation=25, labelsize=7)
    _style(ax)


def fig_forecast_10d():
    """合成版（2×2），用于报告 PDF。"""
    fc = pd.read_csv(RES / "forecast_10d.csv", parse_dates=["ts", "date"])
    ext = pd.read_csv(RES / "daily_extremes.csv", parse_dates=["date"])

    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.7, 1], hspace=0.45, wspace=0.22)

    _fc_curve_axes(fig.add_subplot(gs[0, :]), fc)
    _fc_extremes_axes(fig.add_subplot(gs[1, 0]), ext)
    _fc_time_axes(fig.add_subplot(gs[1, 1]), ext)

    fig.suptitle("未来 10 天负荷预测结果（2021-09-01 ~ 2021-09-10）",
                 fontsize=14, fontweight="bold", x=0.008, ha="left", y=1.0)
    fig.savefig(FIG / "fig_forecast_10d.png")
    plt.close(fig)
    print("-> fig_forecast_10d.png")


def fig_forecast_panels():
    """拆成 3 张独立小图，用于 PPT 第 9 页左半区排版。

    尺寸直接按幻灯片上的实际占位生成（英寸），保证字号在投影下可读，
    且三张图互不遮挡。
    """
    fc = pd.read_csv(RES / "forecast_10d.csv", parse_dates=["ts", "date"])
    ext = pd.read_csv(RES / "daily_extremes.csv", parse_dates=["date"])

    # (a) 上方大图：占满左半区宽度
    fig = plt.figure(figsize=(6.30, 2.55), dpi=220)
    _fc_curve_axes(fig.add_subplot(111), fc)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.90, bottom=0.34)
    fig.savefig(FIG / "fig_fc_curve.png")
    plt.close(fig)
    print("-> fig_fc_curve.png")

    # (b)(c) 下方两张：各占左半区的一半
    for fn, draw in [("fig_fc_extremes.png", _fc_extremes_axes),
                     ("fig_fc_time.png", _fc_time_axes)]:
        fig = plt.figure(figsize=(3.06, 2.15), dpi=220)
        draw(fig.add_subplot(111), ext)
        fig.subplots_adjust(left=0.135, right=0.985, top=0.88, bottom=0.34)
        fig.savefig(FIG / fn)
        plt.close(fig)
        print("->", fn)


if __name__ == "__main__":
    fig_backtest_overview()
    fig_error_analysis()
    fig_forecast_10d()
    fig_forecast_panels()
    print("完成。")
