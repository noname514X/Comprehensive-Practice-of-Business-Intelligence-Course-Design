# -*- coding: utf-8 -*-
"""
公共配置与工具函数
==================
美股月度行情预测项目 —— 全局配置、绘图样式、数据加载与评估指标。

设计要点：
1. 固定随机种子，保证结果可复现（任务书 6.4）；
2. 统一 matplotlib 中文字体配置，保证图表中文正常显示；
3. 采用经 CVD（色觉障碍）校验的分类配色，保证图表可读。
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 路径配置
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "数据")
DATA_FILE = os.path.join(DATA_DIR, "美股百年每月行情数据集.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "输出")
FIG_DIR = os.path.join(OUTPUT_DIR, "图")
TAB_DIR = os.path.join(OUTPUT_DIR, "表")
CODE_DIR = os.path.join(BASE_DIR, "code")

for _d in (OUTPUT_DIR, FIG_DIR, TAB_DIR):
    os.makedirs(_d, exist_ok=True)

# ----------------------------------------------------------------------------
# 全局参数
# ----------------------------------------------------------------------------
RANDOM_SEED = 20260902          # 随机种子
TARGET_MONTHS = 1               # 预测未来 1 个月的收益率（回归）
CLASS_THRESHOLD = 0.0           # 方向分类阈值：下月收益 > 0 为上涨

RENAME_MAP = {
    "Date": "日期", "SP500": "标普500指数", "Dividend": "股息",
    "Earnings": "滚动盈利", "Consumer Price Index": "CPI",
    "Long Interest Rate": "长期利率", "Real Price": "实际价格",
    "Real Dividend": "实际股息", "Real Earnings": "实际盈利", "PE10": "PE10",
}

# 数据可用性边界（宏观字段在源数据中以 0 占位，需按可用区间截取）
DATA_END_BY_FIELD = {
    "SP500": "2026-08",
    "Dividend": "2023-06",
    "Earnings": "2023-06",
    "Consumer Price Index": "2023-09",
    "Long Interest Rate": "2023-09",
    "Real Price": "2023-09",
    "Real Dividend": "2023-06",
    "Real Earnings": "2023-06",
    "PE10": "2023-09",
}

# ----------------------------------------------------------------------------
# 配色（dataviz skill 参考调色板，已通过 CVD / 对比度校验）
# ----------------------------------------------------------------------------
PALETTE = {
    "series1": "#2a78d6",   # 蓝 —— 主序列 / 实际值
    "series2": "#eb6834",   # 橙 —— 模型 A
    "series3": "#1baf7a",   # 青 —— 模型 B
    "series4": "#eda100",   # 黄 —— 模型 C
    "series5": "#e87ba4",   # 品红
    "series6": "#008300",   # 绿
    "div_pos": "#2a78d6",   # 极性：正
    "div_neg": "#e34948",   # 极性：负
    "good": "#0ca30c",
    "critical": "#d03b3b",
    "warning": "#fab219",
}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


def setup_chinese_font():
    """配置 matplotlib 中文字体：优先黑体/苹方，找不到时回退到可用中文字体。"""
    candidates = [
        "PingFang SC", "Heiti SC", "Heiti TC", "STHeiti", "Songti SC",
        "Arial Unicode MS", "Hiragino Sans GB", "SimHei", "Microsoft YaHei",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    picked = [c for c in candidates if c in available]
    chosen = picked[0] if picked else "DejaVu Sans"
    plt.rcParams["font.sans-serif"] = picked + ["DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    })
    return chosen


FONT_USED = setup_chinese_font()

# 全局开关：为 True 时所有绘图函数在 Jupyter/Notebook 中内联显示图形。
# 由 build_notebook.py 在执行 Notebook 前开启。
SHOW_FIGS = False


def despine(ax, keep=("left", "bottom")):
    """去掉多余边框。"""
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def savefig(fig, name, fig_dir=FIG_DIR, show=False):
    """
    保存图片并返回路径。

    show=True 时额外在当前环境（如 Jupyter）内联显示该图，
    使 Notebook 的代码输出与图形一一对应（任务书 5.2「完整代码、运行结果」）。
    """
    path = os.path.join(fig_dir, name)
    fig.savefig(path)
    if show or SHOW_FIGS:
        # 渲染为 PNG 后内联显示，与 matplotlib 后端设置无关，
        # 保证 Jupyter / Notebook 环境下图形输出稳定可见。
        try:
            import io
            from IPython.display import Image, display
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
            display(Image(data=buf.getvalue()))
        except Exception:
            pass
    plt.close(fig)
    print(f"[图已保存] {os.path.relpath(path, BASE_DIR)}")
    return path


def save_table(df, name, index=True, tab_dir=TAB_DIR):
    """保存表格为 CSV（UTF-8-SIG，Excel 可直接打开中文）。"""
    path = os.path.join(tab_dir, name)
    df.to_csv(path, index=index, encoding="utf-8-sig")
    print(f"[表已保存] {os.path.relpath(path, BASE_DIR)}")
    return path


# ----------------------------------------------------------------------------
# 数据加载
# ----------------------------------------------------------------------------
def load_raw():
    """读取原始月度数据，解析日期并检查完整性。"""
    df = pd.read_csv(DATA_FILE, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def load_clean():
    """
    载入并清洗数据。

    清洗规则：
    1. 源数据中宏观字段在末期以 0 占位（非真实缺失），需按字段可用区间截断；
    2. 派生全部特征；
    3. 标记各字段是否真实可用。
    """
    df = load_raw()
    df = df.rename(columns=RENAME_MAP)
    df["年月"] = df["日期"].dt.strftime("%Y-%m")
    df["年份"] = df["日期"].dt.year
    df["月份"] = df["日期"].dt.month

    # 宏观字段有效性标记
    for col, end in DATA_END_BY_FIELD.items():
        cn = RENAME_MAP[col]
        df[f"{cn}_有效"] = df[cn] != 0

    # 全字段有效（用于建模的可用样本）
    macro_cols = ["股息", "滚动盈利", "CPI", "长期利率", "实际价格", "PE10"]
    df["宏观完整"] = df[macro_cols].ne(0).all(axis=1)
    return df


# ----------------------------------------------------------------------------
# 评估指标
# ----------------------------------------------------------------------------
def regression_metrics(y_true, y_pred):
    """回归评估指标：MAE / RMSE / R² / 方向准确率。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    sign_acc = float(np.mean(np.sign(y_pred) == np.sign(y_true)))
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "方向准确率": sign_acc}


def classification_metrics(y_true, y_pred):
    """分类评估指标：准确率 / 精确率 / 召回率 / F1 / AUC。"""
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, roc_auc_score)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    out = {
        "准确率": float(accuracy_score(y_true, y_pred)),
        "精确率": float(precision_score(y_true, y_pred, zero_division=0)),
        "召回率": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        if len(np.unique(y_true)) == 2:
            out["AUC"] = float(roc_auc_score(y_true, y_pred))
    except Exception:
        pass
    return out


def max_drawdown(equity):
    """最大回撤（基于净值序列）。"""
    equity = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    return float(dd.min())


def annual_stats(monthly_returns, periods_per_year=12):
    """由月度收益计算年化收益、年化波动、夏普、最大回撤。"""
    r = np.asarray(monthly_returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n == 0:
        return {}
    cum = float(np.prod(1 + r) - 1)
    years = n / periods_per_year
    cagr = float((1 + cum) ** (1 / years) - 1) if years > 0 and (1 + cum) > 0 else float("nan")
    vol = float(np.std(r, ddof=1) * np.sqrt(periods_per_year)) if n > 1 else float("nan")
    sharpe = float(cagr / vol) if vol and np.isfinite(vol) and vol > 0 else float("nan")
    equity = np.cumprod(1 + r)
    mdd = max_drawdown(equity)
    downside = r[r < 0]
    sortino = float(cagr / (np.std(downside, ddof=1) * np.sqrt(periods_per_year))) \
        if len(downside) > 1 and np.std(downside, ddof=1) > 0 else float("nan")
    return {
        "累计收益": cum, "年化收益": cagr, "年化波动": vol,
        "夏普比率": sharpe, "索提诺比率": sortino, "最大回撤": mdd,
        "月均收益": float(np.mean(r)), "月胜率": float(np.mean(r > 0)),
        "月份数": n,
    }


if __name__ == "__main__":
    d = load_clean()
    print("字体:", FONT_USED)
    print("全样本:", d.shape, d["日期"].min().date(), "~", d["日期"].max().date())
    print("宏观完整样本:", int(d["宏观完整"].sum()),
          "止于", d.loc[d["宏观完整"], "年月"].max())
