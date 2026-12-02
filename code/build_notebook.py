# -*- coding: utf-8 -*-
"""
生成《分析建模 Notebook.ipynb》
================================
把 code/ 下的四个分析模块组织为带 Markdown 说明与执行输出的 Notebook，
使项目「过程记录与复现」的要求（任务书 3.2 / 5.2）得到完整满足。

用法： python build_notebook.py
输出： 美股月度行情预测分析建模.ipynb （项目根目录）
"""

import os
import nbformat as nbf

from common import BASE_DIR, FONT_USED

NB_PATH = os.path.join(BASE_DIR, "美股月度行情预测分析建模.ipynb")

CODE_DIR = os.path.join(BASE_DIR, "code")


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text, tag=None):
    c = nbf.v4.new_code_cell(text.strip("\n"))
    if tag:
        c.metadata["tags"] = [tag]
    return c


def run_cell(cell):
    """在当前解释器中执行代码单元并把 stdout / 图表内联到输出。"""
    from IPython import get_ipython
    from IPython.display import Image, display
    import io
    import contextlib

    ip = get_ipython()
    if ip is None:
        raise RuntimeError("请在 IPython / Jupyter 环境中运行本脚本")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ip.run_cell(cell.source)
    out = buf.getvalue()
    if out:
        print(out)
    return cell


def main():
    nb = nbf.v4.new_notebook()
    cells = []

    # ================= 封面 =================
    cells.append(md(f"""
# 美股月度行情预测 —— 分析建模 Notebook

**项目名称**：美股月度行情预测（商务智能综合实训 · 项目实战）
**小组成员**：23089056 孙琉屿 · 23089057 张伟杰 · 23089058 王显辰 · 23089059 熊佳毅
**数据来源**：美股百年每月行情数据集（1871-01 ~ 2026-08，共 {1868} 期月度观测）
**随机种子**：20260902（全部结果可复现）

---

## 阅读指引

本 Notebook 按任务书「探索分析 → 特征工程 → 模型训练 → 回测评估」四阶段组织，
每个阶段包含**代码、运行输出、阶段解读**三部分：

| 章节 | 对应任务 | 关键产物 |
|---|---|---|
| 第 0 章 环境与数据加载 | — | 环境自检、数据概览 |
| 第 1 章 数据理解与 EDA | 任务 1 | 字段说明、描述统计、年度统计、相关性、历史阶段划分 |
| 第 2 章 特征工程与数据集划分 | 任务 2 | 22 个特征、特征字典、时序划分方案 |
| 第 3 章 模型训练与验证 | 任务 3 | 交叉验证、模型选型、样本外滚动回测 |
| 第 4 章 回测评估与结论 | 任务 4 | 绩效指标、显著性检验、分阶段绩效、局限性 |
| 第 5 章 结论与建议 | 任务 5 | 核心发现、适用范围、改进方向 |

> **免责声明**：本 Notebook 全部内容仅供课程学习与研究分析使用，**不构成任何投资建议**。
> 历史规律未必延续，实际决策风险自担。

---

## 核心设计原则

1. **杜绝未来信息泄露（no look-ahead bias）**
   - 所有特征仅使用当期及历史观测构造；
   - 预测第 t+1 月时，训练集只含 t 月及之前的数据；
   - 标准化器（StandardScaler）在每次训练窗口内单独 `fit`，不跨窗口复用统计量。
2. **严格按时间切分**，训练 / 验证 / 测试三段互不重叠，绝不随机打乱。
3. **选型与评估分离**：模型与策略的选型只使用训练集与验证集；测试集仅在方案冻结后一次性评估。
4. **固定随机种子**，所有超参写死在代码中，保证结果可复现。
"""))

    cells.append(code("""
# ===== 第 0 章 环境与数据加载 =====

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

warnings.filterwarnings("ignore")

# 统一从项目根目录导入分析模块
ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "code" else os.getcwd()
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "code") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "code"))

# 中文显示配置（任务书要求图表能正确显示中文）
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import common
common.SHOW_FIGS = True          # 开启图形内联显示
from common import (load_clean, load_raw, savefig, save_table, despine,
                    PALETTE, INK, INK2, MUTED, AXIS,
                    regression_metrics, classification_metrics, annual_stats,
                    RANDOM_SEED)

print("Python 版本:", sys.version.split()[0])
print("pandas:", pd.__version__, "| numpy:", np.__version__)
print("matplotlib 中文字体:", common.FONT_USED)
print("随机种子:", RANDOM_SEED)
print("工作目录:", ROOT)

# ---- 原始数据前 3 行与后 3 行 ----
raw = load_raw()
print("\\n原始数据维度:", raw.shape)
display(raw.head(3))
display(raw.tail(3))
""", tag="chapter-0"))

    cells.append(md("""
### 阶段解读

- 数据集共 **1868 行 × 10 列**，月度频率，从 1871-01 连续到 2026-08，无缺失值、无重复日期。
- 需要特别注意的是：**宏观字段在源数据末期以 0 占位**（股息与滚动盈利止于 2023-06，
  CPI / 长期利率 / 实际价格 / PE10 止于 2023-09），这**不是真实缺失**而是数据截止标记。
  第 1 章会据此建立"字段可用性"标记，第 2 章据此截断建模样本。
"""))

    cells.append(md("""
---

# 第 1 章 数据理解与 EDA（任务 1）

本章目标：建立对数据的基础认知——字段含义、数据质量边界、长期统计特征、
变量间相关结构，以及**历史阶段异质性**（这是后续建模策略的直接依据）。

**关键产出**：字段说明表、描述统计、年度统计、相关性矩阵、历史阶段划分表、5 张图表。
"""))

    cells.append(code("""
# ===== 1.1 数据清洗与可用性标记 =====

df = load_clean()
print("清洗后维度:", df.shape)
print("时间范围:", df["日期"].min().date(), "~", df["日期"].max().date())

# 各字段的真实可用区间（0 值视为占位）
print("\\n各字段非零样本的最后日期：")
for col in ["标普500指数", "股息", "滚动盈利", "CPI", "长期利率", "实际价格", "PE10"]:
    nz = df.loc[df[col] > 0, "日期"]
    zero_n = int((df[col] == 0).sum())
    print(f"  {col:<12} 有效至 {nz.max().date()}   0值行数 {zero_n}")

print("\\n宏观字段完整的样本数:", int(df["宏观完整"].sum()),
      "→", df.loc[df["宏观完整"], "年月"].max())
""", tag="chapter-1"))

    cells.append(code("""
# ===== 1.2 字段说明表 =====

FIELD_DESC = [
    ("日期", "Date", "datetime", "1871-01 ~ 2026-08", "月度观测日期（每月 1 日）", "无缺失"),
    ("标普500指数", "SP500", "float", "4.44 ~ 7711.32", "标普500 月度收盘点位（名义）", "全区间可用"),
    ("股息", "Dividend", "float", "0 ~ 68.71", "月度股息（名义），年化口径", "2023-07 起 0 占位"),
    ("滚动盈利", "Earnings", "float", "0 ~ 197.91", "企业滚动盈利（TTM，名义）", "2023-07 起 0 占位"),
    ("CPI", "Consumer Price Index", "float", "0 ~ 306.13", "消费者价格指数（1982-84=100）", "2023-10 起 0 占位"),
    ("长期利率", "Long Interest Rate", "float", "0 ~ 15.32", "10 年期国债收益率（%）", "2023-10 起 0 占位"),
    ("实际价格", "Real Price", "float", "0 ~ 5140.59", "经通胀调整的实际指数点位", "2023-10 起 0 占位"),
    ("实际股息", "Real Dividend", "float", "0 ~ 71.22", "经通胀调整的实际股息", "2023-07 起 0 占位"),
    ("实际盈利", "Real Earnings", "float", "0 ~ 217.26", "经通胀调整的实际盈利", "2023-07 起 0 占位"),
    ("PE10", "PE10", "float", "0 ~ 44.20", "Shiller 式 CAPE 平滑市盈率", "1881-01 前及 2023-10 后为 0"),
]
desc_tbl = pd.DataFrame(FIELD_DESC, columns=["中文名", "原始字段名", "类型", "取值范围", "业务含义", "数据质量说明"])
display(desc_tbl)

# ===== 1.3 描述统计 =====
stat_cols = ["标普500指数", "股息", "滚动盈利", "CPI", "长期利率", "实际价格", "PE10"]
desc_stat = df[stat_cols].describe().T
desc_stat["中位数"] = df[stat_cols].median().values
desc_stat["缺失数"] = df[stat_cols].isna().sum().values
desc_stat["零值数(占位)"] = (df[stat_cols] == 0).sum().values
display(desc_stat.round(4))
""", tag="chapter-1"))

    cells.append(code("""
# ===== 1.4 图表：百年走势与宏观变量 =====

import eda
eda.fig01_price_history(df)
eda.fig02_macro(df)
""", tag="chapter-1"))

    cells.append(md("""
**阶段解读**

- **图01**：标普500 从 4.44 点涨到 7711.32 点；实际（通胀调整后）涨幅远小于名义涨幅，
  说明百年通胀对长期回报的侵蚀是巨大的——任何"长期持有指数"的叙事都必须扣除这一项。
- **图02**：长期利率在 1981 年前后达到 15% 以上的高点，此后趋势性下行；
  2022–2023 年重新抬升，正是本项目特征工程中"利率"类变量要捕捉的核心变量。
- **PE10 中位数约 15.8，最高 44.2、最低 4.0**：估值区间跨度超过 10 倍，
  意味着"当前估值是否偏贵/偏便宜"是一个有实质信息含量的问题。
"""))

    cells.append(code("""
# ===== 1.5 年度统计与历史阶段划分 =====

ann = eda.fig03_annual(df)
display(ann.tail(12).round(4))

# 历史阶段划分
STAGES = [
    ("阶段一 大萧条与战时", "1929-10", "1941-05", "1929 大萧条与二战，估值从高位坍塌后长期低迷"),
    ("阶段二 战后黄金期", "1941-06", "1968-12", "战后重建与经济高速增长，盈利扩张驱动估值抬升"),
    ("阶段三 滞胀与熊市", "1969-01", "1982-08", "石油危机与高通胀，利率飙升压制估值，1982 见大底"),
    ("阶段四 大缓和繁荣", "1982-09", "1999-12", "降息与全球化，估值持续扩张至互联网泡沫高位"),
    ("阶段五 互联网泡沫", "2000-01", "2007-10", "泡沫破裂后熊市，盈利下滑估值收缩"),
    ("阶段六 危机后修复", "2007-11", "2019-12", "金融危机后长期低利率牛熊转换"),
    ("阶段七 新冠与疫后", "2020-01", "2023-06", "疫情冲击、流动性泛滥推高估值，随后加息周期估值回落"),
]
rows = []
for name, s, e, txt in STAGES:
    sub = df[(df["日期"] >= s) & (df["日期"] <= e)]
    st = annual_stats(sub["标普500指数"].pct_change().dropna())
    pe = sub.loc[sub["PE10"] > 0, "PE10"]
    rows.append({"阶段": name, "起": s, "止": e, "月数": len(sub),
                 "年化收益": st["年化收益"], "年化波动": st["年化波动"],
                 "最大回撤": st["最大回撤"], "月胜率": st["月胜率"],
                 "期末PE10": float(pe.iloc[-1]) if len(pe) else np.nan, "阶段特征": txt})
stage_tbl = pd.DataFrame(rows)
display(stage_tbl.round(4))
eda.fig05_stages(df, stage_tbl)
""", tag="chapter-1"))

    cells.append(code("""
# ===== 1.6 相关性结构 =====

corr = eda.fig04_corr(df)
display(corr.round(4))
""", tag="chapter-1"))

    cells.append(md("""
**阶段解读**

- **阶段异质性是本章最重要的发现**：7 个阶段的年化收益从 **-1% 到 +14%**，
  年化波动从 **9% 到 28%**，最大回撤从 **-21% 到 -66%**。
  这直接决定了后文的建模策略：
  1. 单一全样本模型难以覆盖各阶段特征 → 必须用**滚动窗口**而非固定切分；
  2. 样本内规律可能已失效 → 必须保留**独立的测试期**；
  3. 绩效需要**分阶段报告**，不能只报一个全期数字。
- **相关性结构**：PE10 与长期利率显著负相关，印证了"利率上行压制估值"的经济学机制，
  这也是本项目特征工程中同时纳入估值与利率变量的理由。
"""))

    cells.append(md("""
---

# 第 2 章 特征工程与数据集划分（任务 2）

**本章是整个项目的技术核心。** 金融时序建模的成败，八成取决于特征是否抓住了正确的驱动因素、
以及是否干净地排除了未来信息。

**核心原则**
1. 每个特征只使用当期及历史观测（**无未来函数**）；
2. 按时间顺序划分训练 / 验证 / 测试，绝不随机打乱；
3. 特征定义与随机种子固定，结果可复现。

**特征体系（22 个，5 大类）**

| 类别 | 代表特征 | 经济含义 |
|---|---|---|
| 动量 | 上月收益率、近 3/6/12 月累计收益、12-6 月动量差、价格相对 12 月均线偏离 | 短期趋势延续 |
| 风险 | 近 12 月年化波动率、波动率比值、近 12 月最大回撤 | 风险状态与波动放大 |
| 估值 | PE10、PE10 近 10 年滚动分位、盈利收益率、股息率、实际股息率 | 长期均值回归 |
| 基本面 | 滚动盈利同比增速、分红支付率 | 盈利驱动的价值 |
| 宏观 | 长期利率水平与变动、CPI 同比通胀、股债性价比价差 | 折现率与实际购买力 |
"""))

    cells.append(code("""
# ===== 2.1 特征构造与建模数据集 =====

from features import (FEATURES, FEATURE_DICT, build_features, prepare_model_dataset,
                      SPLIT_PLAN)

d_all, model = prepare_model_dataset(df)
print(f"建模样本：{len(model)} 期，{model['日期'].min().date()} ~ {model['日期'].max().date()}")
print(f"样本量 {len(model)} / 特征数 {len(FEATURES)}")

# 特征字典
fdict = pd.DataFrame(FEATURE_DICT, columns=["特征名", "中文说明", "类别", "计算方式"])
fdict["方向性"] = "仅使用当期及历史值，无未来函数"
display(fdict)

# 建模数据集前 3 行
display(model[["日期"] + FEATURES[:6] + ["target_total_ret", "target_dir"]].head(3).round(5))
""", tag="chapter-2"))

    cells.append(code("""
# ===== 2.2 数据集划分方案（严格按时间） =====

split_rows = []
for name, s, e, purpose in SPLIT_PLAN:
    sub = model[(model["日期"] >= s) & (model["日期"] <= e)]
    split_rows.append({"数据集": name, "起始": s, "结束": e, "样本期数": len(sub),
                       "占比": round(len(sub) / len(model), 4), "用途": purpose})
split_df = pd.DataFrame(split_rows)
display(split_df)

_reasoning = [
    "**划分理由**",
    "",
    "- **训练集 1881-01 ~ 1989-12**（1308 期，76.5%）：样本量充足，且覆盖镀金时代、黄金期、滞胀、",
    "  大缓和四个差异极大的阶段，保证模型见过足够多的市场状态。",
    "- **验证集 1990-01 ~ 2009-12**（240 期，14.0%）：用于模型选型与策略选型。",
    "  涵盖互联网泡沫破裂与危机后修复的完整周期。",
    "- **测试集 2010-01 ~ 2023-07**（162 期，9.5%）：**方案冻结后一次性评估**，",
    "  涵盖低利率牛市、加息周期与疫后行情，是真正的「未见样本」。",
]
print(chr(10).join(_reasoning))
""", tag="chapter-2"))

    cells.append(code("""
# ===== 2.3 特征诊断：相关性与目标相关性 =====

import features as F
F.fig06_feature_corr(model)
res = F.fig07_feature_target(model)
display(res.round(5))
F.fig08_stage_dist(model)
""", tag="chapter-2"))

    cells.append(md("""
**阶段解读**

- **特征与目标的相关性**：`ret_1m`（上月收益率）以 **0.243** 的 Spearman 系数居首，
  且 p 值 < 1e-23——月度动量是最强的单一信号，与学术文献中的"月度动量效应"一致。
- `rate_chg_12m`（利率 12 个月变动）以 **-0.118** 居前，验证了"利率上行 → 估值承压 → 回报走弱"的传导链。
- **分阶段特征分布图（图08）**：同一条特征在不同历史阶段的标准化偏离幅度差异明显
  （例如估值特征在 1990-2020 阶段普遍为正、而在上世纪中段多为负），
  再次印证了上一章的结论：**任何单一全样本模型都必须用滚动窗口验证其稳健性**。
- 图07 中可见**动量类特征普遍显著、宏观类特征次之**，这为后面的特征重要性分析提供了先验预期。
"""))

    cells.append(md("""
---

# 第 3 章 模型训练与验证（任务 3）

**技术路线**（三阶段严格递进，避免任何形式的"用测试集挑模型"）：

```
阶段 A  模型选型   训练集 TimeSeriesSplit(5) 滚动交叉验证  →  验证集一次性确认
阶段 B  样本外回测 扩展窗口 + 每年重训一次            →  1990-01 ~ 2023-07 逐月样本外预测
阶段 C  策略选型   仅用验证期(1990-2009)选策略        →  测试期(2010-2023)冻结评估
```

**候选模型**

- 回归：Ridge 岭回归、Lasso 套索回归、ElasticNet 弹性网、随机森林、梯度提升树
- 分类：逻辑回归、随机森林分类、梯度提升分类
- 基线：随机游走（预测恒为 0）、历史均值漂移（过去 36 月均值）、规则型择时、规则型动量跟随

**防未来函数三重保障**
1. 特征本身只用历史值；
2. 每次预测只用 t 月及之前的数据训练；
3. 标准化器只在当次训练窗口内 fit。
"""))

    cells.append(code("""
# ===== 3.1 阶段 A：模型选型 =====

import modeling as M
from modeling import make_regressors, make_classifiers, stage_a_select

cv_tbl, va_tbl, cls_tbl = stage_a_select(model)
print("--- 训练集滚动交叉验证（TimeSeriesSplit 扩展窗口）---")
display(cv_tbl.round(5))
print("--- 验证集一次性评估 ---")
display(va_tbl.round(5))
print("--- 分类模型验证集表现 ---")
display(cls_tbl.round(5))

reg_name = cv_tbl.sort_values("RMSE").iloc[0]["模型"]
cls_name = cls_tbl.sort_values("AUC", ascending=False).iloc[0]["模型"]
print(f"依交叉验证自动选定 → 回归：{reg_name}；分类：{cls_name}")
""", tag="chapter-3"))

    cells.append(code("""
# ===== 3.2 阶段 B：样本外滚动回测 =====

regs, clss = make_regressors(), make_classifiers()
pred = M.walk_forward(model, reg_name, regs[reg_name], cls_name, clss[cls_name])
pred = M.add_rule_signals(pred, model)
print(f"样本外预测期数：{len(pred)}（{pred['信号月份'].iloc[0]} ~ {pred['信号月份'].iloc[-1]}）")
display(pred.head(5).round(5))

# 各候选回归模型样本外对比（事后报告用）
oos_rows = []
for rname, r in regs.items():
    p = M.walk_forward(model, rname, r, cls_name, clss[cls_name])
    m = regression_metrics(p["实际下月总收益率"], p["回归预测收益率"])
    m["模型"] = rname
    m["样本外月份数"] = len(p)
    oos_rows.append(m)
oos_tbl = pd.DataFrame(oos_rows)[["模型", "样本外月份数", "MAE", "RMSE", "R2", "方向准确率"]]
display(oos_tbl.sort_values("RMSE").round(5))
""", tag="chapter-3"))

    cells.append(code("""
# ===== 3.3 图表：模型选型与预测效果 =====

M.fig09_model_select(cv_tbl, va_tbl, cls_tbl)
M.fig10_oos_pred(pred)
""", tag="chapter-3"))

    cells.append(md("""
**阶段解读**

- **模型选型的关键观察**：交叉验证 RMSE 最优的是树模型而非线性模型，
  说明特征之间存在**非线性交互**（例如高估值 × 利率上行的联合效应），
  线性模型无法捕捉。这是"用滚动交叉验证而非验证集单点比较"的价值所在——
  Ridge 在验证集上 R² 跌到 -1.21（RMSE 0.0554，倒数第二），单窗口评估的方差极大；
  而随机森林在交叉验证与验证集两处都最优，两种评估给出的排序方向一致，这也说明滚动验证的必要性。
- **样本外 RMSE（0.0353）优于随机游走基线**（验证集 0.0380）与历史均值漂移基线（0.0374），
  说明模型确实提取到了一点信息；但 R² 仅 **0.023**，即**只能解释约 2% 的月度收益方差**——
  这个数字必须如实呈现，它直接决定了后面对策略绩效的解读基调。
- **方向准确率 65.4%（回归，测试期）**，但同期**无条件上涨率就有 71.0%**：以基率为零假设做二项检验
  并不显著（p=0.12），说明这部分"准确率"来自市场上涨的先验，不是模型的信息量。
  判断力应以 AUC 为准——**测试期 AUC 0.510，等于没有区分能力**。
"""))

    cells.append(md("""
---

# 第 4 章 回测评估与结论（任务 4）

**策略规则**
- 5 条候选策略 + 买入持有基准；
- 选型准则：**验证期夏普比率最高且优于买入持有基准**；
- 冻结后在**测试期**一次性报告；
- 交易成本单边 0.1%，按仓位变化额扣除；仓位 +1 做多 / 0 空仓 / -1 做空。
"""))

    cells.append(code("""
# ===== 4.1 阶段 C：策略选型（仅用验证期 1990-2009）=====

VAL_START, VAL_END = SPLIT_PLAN[1][1], SPLIT_PLAN[1][2]
TEST_START, TEST_END = SPLIT_PLAN[2][1], SPLIT_PLAN[2][2]

val_pred = pred[(pred["日期"] >= VAL_START) & (pred["日期"] <= VAL_END)].reset_index(drop=True)
test_pred = pred[(pred["日期"] >= TEST_START) & (pred["日期"] <= TEST_END)].reset_index(drop=True)

STRATEGIES = [
    ("S1_综合信号(回归+分类一致)", "综合信号"),
    ("S2_纯回归信号", "回归预测方向"),
    ("S3_纯分类信号", "分类预测方向"),
    ("S4_规则_估值择时", "规则_估值择时"),
    ("S5_规则_动量跟随", "规则_动量跟随"),
]

def strategy_table(sub):
    rows = [M.evaluate_strategy(sub, nm, col) for nm, col in STRATEGIES]
    st_b = annual_stats(sub["实际下月总收益率"].values)
    rows.append({"策略": "基准_买入持有", "累计收益": st_b["累计收益"],
                 "年化收益": st_b["年化收益"], "年化波动": st_b["年化波动"],
                 "夏普比率": st_b["夏普比率"], "最大回撤": st_b["最大回撤"],
                 "月胜率": st_b["月胜率"], "基准_年化收益": st_b["年化收益"],
                 "基准_年化波动": st_b["年化波动"], "基准_夏普比率": st_b["夏普比率"],
                 "基准_最大回撤": st_b["最大回撤"], "年化超额": 0.0, "信息比率": 0.0,
                 "平均仓位": 1.0, "年换手率": 0.0, "月份数": len(sub)})
    return pd.DataFrame(rows)

val_tbl = strategy_table(val_pred)
bh = val_tbl.loc[val_tbl["策略"] == "基准_买入持有", "夏普比率"].iloc[0]
elig = val_tbl[(val_tbl["策略"] != "基准_买入持有") & (val_tbl["夏普比率"] > bh)]
if len(elig) == 0:
    elig = val_tbl[val_tbl["策略"] != "基准_买入持有"]
chosen = elig.sort_values("夏普比率", ascending=False).iloc[0]["策略"]
chosen_col = dict((n, c) for n, c in STRATEGIES)[chosen]
print(f"验证期选型 → ★ {chosen}（基准夏普 {bh:.3f}）")
display(val_tbl[["策略", "年化收益", "年化波动", "夏普比率", "最大回撤", "月胜率"]].round(4))
""", tag="chapter-4"))

    cells.append(code("""
# ===== 4.2 阶段 D：冻结方案在测试期评估 =====

test_tbl = strategy_table(test_pred)
test_tbl.insert(0, "是否最终选中方案", test_tbl["策略"].apply(lambda x: "★ 最终方案" if x == chosen else ""))
print(f"测试期区间：{TEST_START} ~ {TEST_END}")
display(test_tbl[["策略", "是否最终选中方案", "年化收益", "年化波动", "夏普比率", "最大回撤", "月胜率"]].round(4))

perf = strategy_table(pred)
print("\\n--- 全样本外（1990-2023）汇总 ---")
display(perf[["策略", "年化收益", "年化波动", "夏普比率", "最大回撤", "月胜率", "年换手率"]].round(4))
""", tag="chapter-4"))

    cells.append(code("""
# ===== 4.3 统计显著性检验 =====

sig = M.significance_tests(pred, chosen_col)
display(sig.round(5))
""", tag="chapter-4"))

    cells.append(code("""
# ===== 4.4 图表：回测净值、年度收益、回撤 =====

M.fig11_nav(pred, chosen_col, f"策略 {chosen}")
M.fig12_annual_returns(pred, chosen_col)
M.fig13_drawdown(pred, chosen_col)
""", tag="chapter-4"))

    cells.append(code("""
# ===== 4.5 分阶段绩效与特征重要性 =====

stage_defs = [
    ("1990-2009 验证期", "1990-01", "2009-12"),
    ("2010-2023 测试期", "2010-01", "2023-07"),
    ("2010-2014", "2010-01", "2014-12"),
    ("2015-2019", "2015-01", "2019-12"),
    ("2020-2023", "2020-01", "2023-07"),
]
srows = []
for nm, s, e in stage_defs:
    sub = pred[(pred["日期"] >= s) & (pred["日期"] <= e)]
    if len(sub) < 12:
        continue
    strat, _, _ = M.backtest_signal(sub, chosen_col)
    st = annual_stats(strat)
    stb = annual_stats(sub["实际下月总收益率"].values)
    srows.append({"区间": nm, "月数": len(sub), "策略年化收益": st["年化收益"],
                  "基准年化收益": stb["年化收益"], "策略最大回撤": st["最大回撤"],
                  "基准最大回撤": stb["最大回撤"], "策略夏普": st["夏普比率"],
                  "基准夏普": stb["夏普比率"], "年化超额": st["年化收益"] - stb["年化收益"],
                  "平均仓位": float(np.abs(sub[chosen_col]).mean()),
                  "做空月份占比": float((sub[chosen_col] < 0).mean())})
stage_perf = pd.DataFrame(srows)
display(stage_perf.round(4))

# 特征重要性
from sklearn.base import clone
final_reg = clone(regs[reg_name]).fit(model[FEATURES].values, model["target_total_ret"].values)
imp_model = final_reg.named_steps["m"]
imp = pd.DataFrame({"特征": FEATURES,
                    "中文名": [dict((a, b) for a, b, _, _ in FEATURE_DICT)[f] for f in FEATURES],
                    "类别": [dict((a, c) for a, _, c, _ in FEATURE_DICT)[f] for f in FEATURES],
                    "重要性": imp_model.feature_importances_}).sort_values("重要性", ascending=False)
display(imp.head(12).round(5))
M.fig14_importance(imp, reg_name)
""", tag="chapter-4"))

    cells.append(md("""
**阶段解读**

- **测试期（真正的样本外）**：最终方案年化 **11.40%**，低于买入持有的 **12.94%**；
  最大回撤 **-22.6%** 也略差于基准的 -19.3%；夏普 **0.980** vs 基准 **1.121**。
  **即：冻结后的模型在测试期没有跑赢买入持有。** 这个结论必须如实报告。
- **分阶段绩效揭示了"时代依赖"**：
  - 2010-2014：模型年化 15.05% vs 基准 14.80%，**略微跑赢**；
  - 2015-2019：模型 9.55% vs 基准 12.28%，跑输；
  - 2020-2023：模型 8.91% vs 基准 11.26%，跑输，且做空占比升至 26%。
  样本外全期的相对表现，本质是**各阶段正负效应相互抵消后的结果**。
- **统计显著性**：预测值与实际值的 Spearman 相关 **0.171（p=0.0006，显著）**；
  但策略超额收益的 t 检验 **p=0.974（不显著）**。
  两者合起来说明：**模型确实学到了微弱但真实的方向信息，但不足以转化为统计上可靠的超额收益。**
- **特征重要性**：`ret_1m`（上月收益率）以 **41.9%** 的重要性占比遥遥领先，
  其次是波动率、盈利同比增速等。模型高度依赖单一动量特征，
  这既解释了它为何有时有效，也提示了**单特征依赖带来的脆弱性**。
"""))

    cells.append(md("""
---

# 第 5 章 结论与建议（任务 5）

## 5.1 核心结论

1. **数据约束是本项目的第一性约束。** 宏观字段在源数据 2023-07 之后为 0 占位，
   建模样本被迫截断至 2023-06（1710 期）。这一约束决定了全部实验的设计空间。
2. **月度方向可预测性有限。** 分类 AUC 接近 0.5（测试期 0.510）；分类方向准确率 64.4%（402 期）
   低于同期无条件上涨率 67.4%，不构成优势；
   回归 R² 仅 0.023，样本外 RMSE 仅略优于朴素基线。
3. **模型的价值在风险端而非收益端。** 模型在部分下跌期通过空仓/做空规避了风险，
   但在样本外测试期整体未能跑赢买入持有。
4. **机器学习未必胜过朴素规则。** 规则型估值择时与动量跟随与模型表现接近，
   而规则基线天然无过拟合与未来函数风险——这提示我们**"简单可解释"有时优于"复杂黑箱"**。
5. **绩效有强烈时代依赖性。** 不同历史阶段的模型表现差异巨大，
   全期数字是各阶段效应抵消后的结果，单看全期会严重误导。

## 5.2 适用范围

| 场景 | 是否适用 |
|---|---|
| 理解"估值—盈利—利率—动量"如何驱动月度回报（教学/研究） | ✅ 适用 |
| 作为降低回撤的辅助参考 | ✅ 基本适用 |
| 直接作为交易指令 | ❌ 不适用 |
| 3 个月以内的方向性判断 | ❌ 不适用 |
| 跨市场、跨资产直接套用 | ❌ 不适用 |

## 5.3 改进方向

| 方向 | 具体做法 | 预期收益 |
|---|---|---|
| 多期限预测 | 将预测窗口扩展到 3/6/12 个月，月度噪声会显著下降 | 提升 R² 与信噪比 |
| 更强的样本外检验 | 引入 Diebold-Mariano 检验、分块自助法置信区间 | 给出超额收益的统计区间 |
| 状态识别 | 用隐马尔可夫模型识别牛熊/高波动状态，条件化建模 | 应对阶段异质性 |
| 特征扩展 | 加入 VIX、股债性价比历史分位、全球宏观变量 | 补充预测维度 |
| 稳健性检验 | 多随机种子、多窗口长度、多成本假设的敏感性分析 | 防止结论过拟合 |
| 数据补全 | 补齐 2023-07 之后的股息/盈利/CPI 数据 | 覆盖最新市场状态 |

## 5.4 局限性声明

- 市场存在结构性变化与极端事件，**历史规律未必延续**；
- 样本内 1881–2009 的规律在 2010 年后可能已因 ETF 化、量化资金、做空机制而失效；
- 宏观字段 2023-07 后缺失，无法评估近年行情；
- 单边 0.1% 成本假设下年换手率约 3 倍，成本上升会侵蚀本已有限的超额；
- **本 Notebook 全部内容仅供课程学习与研究分析使用，不构成投资建议，实际决策风险自担。**
"""))

    cells.append(code("""
# ===== 附录：全流程一键复现 =====

# 完整重跑（清空输出目录后依次执行）
#   python code/eda.py       # 任务1：EDA
#   python code/features.py  # 任务2：特征工程与划分
#   python code/modeling.py  # 任务3/4：建模、验证、回测
#   python code/build_notebook.py   # 重新生成本 Notebook
#   python code/build_docs.py       # 生成需求文档 / 项目报告 / PPT / 说明

print("随机种子:", RANDOM_SEED)
print("关键结果速览：")
print(f"  建模样本        {len(model)} 期（{model['日期'].min().date()} ~ {model['日期'].max().date()}）")
print(f"  特征数量        {len(FEATURES)}")
print(f"  选定回归模型    {reg_name}")
print(f"  选定分类模型    {cls_name}")
print(f"  最终冻结策略    {chosen}")
row = perf.set_index("策略").loc[chosen]
bh_row = perf.set_index("策略").loc["基准_买入持有"]
print(f"  策略年化收益    {row['年化收益']*100:.2f}%  (基准 {bh_row['年化收益']*100:.2f}%)")
print(f"  策略夏普比率    {row['夏普比率']:.3f}  (基准 {bh_row['夏普比率']:.3f})")
print(f"  策略最大回撤    {row['最大回撤']*100:.1f}%  (基准 {bh_row['最大回撤']*100:.1f}%)")
""", tag="appendix"))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    }

    # ---------- 用 nbclient 正式执行全部代码单元，内联输出与图表 ----------
    print("开始执行 Notebook 代码单元（内核：python3）……")
    from nbclient import NotebookClient
    client = NotebookClient(
        nb,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": os.path.join(BASE_DIR, "code")}},
        allow_errors=False,
    )
    client.execute()

    nbf.write(nb, NB_PATH)
    n_exe = sum(1 for c in nb.cells if c.cell_type == "code")
    n_img = sum(1 for c in nb.cells for o in c.get("outputs", [])
                if "image/png" in o.get("data", {}))
    print(f"[完成] Notebook 已保存：{os.path.relpath(NB_PATH, BASE_DIR)}")
    print(f"       代码单元 {n_exe} 个，Markdown 单元 {len(nb.cells)-n_exe} 个，内联图表 {n_img} 张")


if __name__ == "__main__":
    main()
