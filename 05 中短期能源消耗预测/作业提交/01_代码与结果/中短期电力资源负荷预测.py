#!/usr/bin/env python
# coding: utf-8

# # 中短期电力资源负荷预测 —— 分析建模 Notebook
# 
# **项目**：某地区电网 15 分钟粒度负荷的 **未来 10 天滚动预测** 与 **日极值预测**
# **数据**：2018-01-01 ~ 2021-08-31 历史负荷 / 逐日气象 / 检修工单；预测窗口 2021-09-01 ~ 09-10
# **成员**：23089056 孙琉屿　23089057 张伟杰　23089058 王显辰　23089059 熊佳毅
# **任务书**：《中短期电力资源负荷预测项目任务书 V1.0.0》
# 
# ---
# 
# 这个 Notebook 是项目的**主交付代码**：按「数据读取 → 清洗对齐 → 检修解耦 → 异常识别 → 日历推断 → 特征工程 → 模型 → 回测 → 基准对比 → 消融 → 预测 → 极值 → 可视化」的顺序，
# 把每一步的**代码、运行结果、以及"为什么这样做 / 结果说明什么"**放在一起。
# 
# - 代码模块位于 `analysis/src/`（`config` / `data_loader` / `calendar_map` / `features` / `model` / `backtest` / `predict` / `benchmark` / `ablation` / `make_figures`），本 Notebook 逐步调用并展示中间结果；
# - 数据位于 `数据/train`、`数据/test`；中间缓存写到 `analysis/cache/`，结果写到 `analysis/results/`，图写到 `analysis/figures/`；
# - 全部命令在本目录（`01_代码与结果`）执行，脚本内部用 `Path(__file__).resolve().parents[2]` 定位根目录，因此在任意工作目录下都能跑通；
# - 随机种子固定为 `SEED = 20240915`，LightGBM 全部 `deterministic=True`，**同一环境下结果可完全复现**。

# ## 目录
# 
# | 步骤 | 内容 | 关键产出 |
# |---|---|---|
# | 0 | 环境与路径 | 依赖版本、随机种子 |
# | 1 | 数据读取与质量体检 | 三源结构、388 缺口 / 1277 零值 / 8 种工单时间格式 |
# | 2 | 检修工况解耦 | 全开→0、半开→0.51 的实证依据 |
# | 3 | 两层异常检测 | 稳健 z 分数 1247 点 + 局部跌落 231 点 |
# | 4 | 数据驱动的休息日日历 | 162 个实际休息日、`rest_ratio` 折减比 |
# | 5 | 特征工程与 level-shape 分解 | 33 个日级特征 + 25 个 15 分钟残差特征 |
# | 6 | 8 切点滚动回测 | MAPE 3.303% / R² 0.869 |
# | 7 | 基准模型对比 | 优于 Seasonal-7d / Persistence-1d / 中位数 |
# | 8 | 特征消融 | `rest_ratio` 最优，0/1 标记与疫情标记无益 |
# | 9 | 最终训练 + 未来 10 天预测 | `forecast_10d.csv`（960 × 17） |
# | 10 | 日最大 / 最小负荷及出现时刻 | `daily_extremes.csv`（10 × 16） |
# | 11 | 可视化 | 回测总览 / 误差结构 / 预测曲线 |
# | 12 | 总结与交付清单 | 结论、局限、复现方式 |

# ## 步骤 0　环境与路径
# 
# **为什么先做这一步**：本项目有 10 个代码模块相互引用（`features` 被 `model`/`backtest`/`predict` 共用），
# 必须先固定 `sys.path` 与工作目录，才能保证 **Notebook、脚本、回测、预测四处的特征构造是同一份代码**——
# 这是避免 train-serving skew（训练与推理特征口径不一致）的前提。
# 
# `matplotlib` 使用 `Agg` 后端：Notebook 内不弹窗，图统一存成 PNG 供报告与 PPT 引用。

# In[1]:


import sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path.cwd()                        # 提交包根目录：01_代码与结果
sys.path.insert(0, str(ROOT / "analysis" / "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                    # 不弹窗，图直接落盘
from IPython.display import display, Image

import config as C
import data_loader as DL
import calendar_map as CM
import features as F
import model as M
import backtest as BT
import predict as P
import benchmark as BM
import make_figures as MF

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)

print("工作目录 :", ROOT)
print("数据目录 :", C.DATA_DIR)
print("缓存目录 :", DL.CACHE)
print("pandas %s | numpy %s" % (pd.__version__, np.__version__))
import lightgbm, sklearn
print("lightgbm %s | scikit-learn %s" % (lightgbm.__version__, sklearn.__version__))
print("随机种子 :", C.SEED, "（LightGBM deterministic=True，结果可复现）")


# ## 步骤 1　数据读取与质量体检
# 
# **为什么这样读**：三份附件全部是 **GBK 编码**，且负荷表的列名带全角括号（`总有功功率（kw）`）、
# 时间戳无前导零（`2018/1/1 0:00`）——直接用默认 UTF-8 读会报错或产生乱码列名，所以先按 GBK 解码、再统一列名。
# 
# **为什么要体检**：任务要求"分析负荷数据的异常与规律"，而异常处理的口径完全取决于数据本身长什么样。
# 因此在写任何模型之前，先量清楚四件事：时间轴是否连续、有没有零值、气象是否唯一、工单格式是否统一。

# In[2]:


# 1.1 原始负荷（GBK，列名含全角括号、时间无前导零）
load_raw = pd.read_csv(C.TRAIN_DIR / "附件1-区域15分钟负荷数据.csv", encoding="gbk")
print("负荷原始:", load_raw.shape)
print("列名:", list(load_raw.columns))
display(load_raw.head(3))


# In[3]:


# 1.2 气象（逐日，不是逐小时）+ 工单（纯文本，逐行正则解析）
wx_raw = pd.read_csv(C.TRAIN_DIR / "附件2-气象数据.csv", encoding="gbk")
print("气象原始:", wx_raw.shape)
display(wx_raw.head(3))

wo_lines = (C.TRAIN_DIR / "附件3：工单_train.txt").read_text(encoding="gbk").splitlines()
print("\n工单原始行数:", len(wo_lines))
for ln in wo_lines[:3]:
    print("  ", ln)


# ### 1.3 质量体检：把"数据长什么样"量成数字
# 
# 体检发现四类结构性问题，它们直接决定了后面的清洗口径：
# 
# 1. **时间轴不连续**：128,156 行负荷本该对应 1,339 天 × 96 = 128,544 个时点，缺 **388 个点（0.30%）**；
# 2. **1,277 个零负荷点**：不是缺测，而是检修停机（下一步验证）；
# 3. **气象 5 个日期重复**（组内字段完全一致，去重即可）；
# 4. **工单时间字段 8 种写法**（`2018-01-01 00:45:00` / `2018年01月30日22:15:00` / `11点` / `11点半` / `11点15` / `11点15分` …），
#    若按单一格式解析会丢掉大部分记录。

# In[4]:


# 1.3 体检：缺口 / 零值 / 气象重复 / 工单时间写法
import re

ts = pd.to_datetime(load_raw.iloc[:, 0].astype(str).str.strip(), format="%Y/%m/%d %H:%M")
full_ts = pd.date_range(ts.min(), ts.max(), freq="15min")
print("负荷行数      :", len(ts))
print("完整时间轴    :", len(full_ts))
print("缺口          :", len(full_ts) - len(ts), "点")
print("零负荷点      :", int((pd.to_numeric(load_raw.iloc[:, 1], errors='coerce') == 0).sum()))
print("重复时间戳    :", int(ts.duplicated().sum()))

dup_dates = wx_raw.iloc[:, 0][wx_raw.iloc[:, 0].duplicated(keep=False)]
print("\n气象重复日期  :", sorted(set(dup_dates.tolist())), "-> 共",
      len(dup_dates) - dup_dates.nunique(), "行需要去重")

# 工单：把时间字段的数字统一替换成 #，得到"写法"的指纹，统计每种写法各多少条
shapes = {}
for ln in wo_lines:
    m = DL.WO_RE.match(ln.strip())
    if not m:
        continue
    sig = re.sub(r"\d", "#", m.group("time").strip())
    shapes[sig] = shapes.get(sig, 0) + 1
print("\n工单时间写法（数字->#）：")
for k, v in sorted(shapes.items(), key=lambda x: -x[1]):
    print("  %-28s %4d 条" % (k, v))
print("合计 %d 条 / 原始 %d 行" % (sum(shapes.values()), len(wo_lines)))


# **阶段结论**：8 种写法合计 3,077 条，与原始行数完全一致 —— 说明只要正则写得足够容错，**一条都不用丢**。
# 这一步定下来的解析器（`DL.WO_RE` + `DL._parse_time`）在后面训练期与预测期共用，不会出现"训练期能解析、预测期解析失败"的口径分裂。

# ### 1.4 构建 15 分钟主表（对齐方案）
# 
# 三个数据源粒度不同（15 分钟 / 逐日 / 事件），对齐方式做了刻意区分：
# 
# | 数据源 | 对齐方式 | 为什么 |
# |---|---|---|
# | 负荷 | 以完整 15 分钟时间轴左连接，缺口**保持 NaN** | 插值会把缺测伪装成真实值，污染后续统计与回测 |
# | 气象 | **当日值向下对齐**，广播到该日 96 个时点 | 附件 2 只有日最高/最低温与昼/夜天气，本质是日尺度量；插值会凭空造出虚假的日内温度曲线 |
# | 工单 | 按时间戳**精确匹配**，不做窗口扩展 | 工单时间戳本身就在 15 分钟栅格上（分钟数 ∈ {0,15,30,45}） |

# In[5]:


# 1.4 构建主表并落缓存（后续所有步骤都读这份缓存，保证口径一致）
df = DL.build_dataset()
df.to_csv(DL.CACHE / "load.csv", index=False)

print("主表:", df.shape, " 列数:", len(df.columns))
display(df[["ts", "y", "maint", "state", "tmax", "tmin", "day_type", "is_holiday"]].head(6))

# 预测期骨架（无负荷真值，只有气象/工单/日历）
tf = DL.build_test_frames()
tf.to_csv(DL.CACHE / "test_features.csv", index=False)
print("\n测试骨架:", tf.shape, "| 检修点:", int(tf["is_maint"].sum()))


# **阶段成果**：主表 `128,544 × 38`，时间轴连续、无重复，负荷缺口保持 NaN，气象与工单已对齐并派生出日历特征。
# `maint` 列即"检修折减系数"（1.0 正常 / 0.51 半开 / 0.0 全开），这是下一步解耦的基础。

# ## 步骤 2　检修工况解耦：把"折减"从负荷里剥出来
# 
# **为什么这么做**：任务书特别强调「检修导致产能归零或减半是**真实工况**，不是异常」。
# 如果把这些点当异常删掉，模型会失去"停机日"的样本；如果直接拿原始负荷去拟合，
# 模型又会把"0 负荷"当成一种"正常形态"学进去，污染日内形状。
# 
# **做法**：把负荷看成 `观测值 = 潜在负荷 × 检修折减`，
# - `全开 / 开`（1,277 条）：线路停机 → 潜在负荷不可观测，置 NaN；
# - `半开`（1,800 条）：约半负荷运行 → `y_base = y / 0.51` 还原成潜在负荷参与建模，预测时再乘回 0.51。
# 
# **为什么是 0.51**：不是拍的，是用同日非检修点的日均负荷做基准反算出来的（见下）。

# In[6]:


# 2.1 检修点与零负荷点是否一一对应
d = F.decompose(df)

zero_mask = d["y"] == 0
maint_zero = d["maint"] <= 0.05
print("零负荷点            :", int(zero_mask.sum()))
print("「全开/开」工单点    :", int(maint_zero.sum()))
print("零负荷 ∩ 停机工单    :", int((zero_mask & maint_zero).sum()),
      "  （=1,277 表示一一对应，既无遗漏也无多余）")

print("\n开关状态分布:", d["state"].value_counts(dropna=True).to_dict())


# In[7]:


# 2.2 半开点的实测折减比：以同日非检修点的日均负荷为正常水平基准
day_clean_mean = (d[d["maint"] >= 0.99].groupby("date")["y"].mean().rename("day_mean"))
half = d[d["maint"].between(0.3, 0.8)].copy()
half["ratio"] = half["y"] / half["date"].map(day_clean_mean)

print("半开点数量:", len(half))
print("折减比中位数: %.3f" % half["ratio"].median())
print("落在 0.45~0.55 的比例: %.1f%%" % (100 * half["ratio"].between(0.45, 0.55).mean()))
print("四分位:", np.round(half["ratio"].quantile([.25, .5, .75]).values, 3))


# **阶段结论**：
# - 1,277 个零负荷点与 1,277 条「全开/开」工单**完全一一对应**，说明零值是真实停机而非缺测 —— 因此**保留行、只置空潜在负荷**；
# - 半开点折减比中位数 **0.50**、绝大多数落在 0.45~0.55，0.51 的系数成立。
# 
# **这一步带来的建模红利**：检修不再是"要拟合的目标"，而是**已知的确定性乘法因子**。
# 模型只对潜在负荷建模，最后一步乘回折减系数 → 回测里停机点的命中率天然是 **100%**（见步骤 6 的 `hit0` 列）。

# ## 步骤 3　两层异常检测：区分"采集异常"与"真实工况"
# 
# **为什么需要两层**：原始负荷里有大量「骤降后立刻恢复」的孤立尖刺（例如 2021-04-30 多个点从 19 万骤降到 9 万）。
# 这类点与检修在数值上都表现为"低"，但性质完全不同：检修有工单佐证，异常没有。
# 
# - **第一层 · 全局稳健 z 分数**：按 15 分钟时段（slot）分组，用 `r = 潜在负荷 / 当日均值` 归一化（消除水平差异），
#   再用 MAD×1.4826 估计稳健中心与尺度，`|z| > 6` 判离群 —— 抓"相对同一时刻的历史分布明显偏离"的点；
# - **第二层 · 局部跌落**：9 点居中滚动中位数比值 `y / roll_med(9) < 0.85` 且非检修 —— 抓"相对自身邻域突然掉下去"的点，
#   对孤立单点比全局统计更敏感。
# 
# **处理方式**：只把 `y_base` 置为 NaN（视同缺失），**不删除任何时间行**、不动原始 `y` 与时间戳 ——
# 既让后续所有稳健统计自动规避坏点，又保留事后追溯能力。

# In[8]:


# 3 两层异常检测
tr = F.clean_outliers(d)
n_z = int(tr["is_outlier"].sum())
n_dip = int(tr["is_dip"].sum())
n_all = int(tr["is_anomaly"].sum())
print("第一层 稳健 z 分数命中 :", n_z)
print("第二层 局部跌落命中   :", n_dip)
print("两层去重后合计       :", n_all, "  （占全表 %.2f%%）" % (100 * n_all / len(tr)))
print("\n异常点年度分布:")
print(tr[tr["is_anomaly"] == 1].groupby(tr["date"].dt.year).size().rename("异常点数").to_string())
print("\n潜在负荷可用点:", int(tr['y_base'].notna().sum()))


# **阶段解读**：合计标记 **1,270 点（约 1.0%）**，其中 2019 年最多（767 点）—— 该年采集质量最差，
# 这与后面回测中 2019 年相关切点误差偏大是同一件事的两面。
# 
# 注意 `is_outlier` 与 `is_dip` 命中有重叠（1,247 + 231 > 1,270），说明两层是**互补**而非重复：
# 一部分点只有局部跌落特征、全局 z 分数并不显著（因为这些点所在日的整体水平也偏低，被同日均值归一化吸收掉了）。

# ## 步骤 4　数据驱动的休息日日历（替代官方节假日表）
# 
# **为什么不用官方日历**：本数据上官方节假日表**不可靠**。两类反例都在数据里能直接看到：
# - **调休上班日**：2021-05-04/05 官方标为假期，但负荷与普通工作日无异（`rest_ratio ≈ 1.01`）；
# - **未登记的实际休息日**：历史上推断出 162 个休息日，其中不少不在官方节假日表内。
# 
# **做法**（`calendar_map.infer_rest_days`）：
# 1. 以「同月 + 同星期几」的历史中位数为参考基线（排除官方节假日与疫情期）；
# 2. 算当日偏离比 `rest_ratio = 当日均值 / 基线`；
# 3. 迭代两轮重估基线，避免少数低负荷日污染基线；
# 4. 连续 ≥2 天偏离比 < 0.90 判为休息段 → `is_rest_day`，并估计折减系数 `rest_factor`；
# 5. 预测期没有真值，用「该 (月份, 星期几) 成为休息日的历史频率」外推（`project_rest_days`）。

# In[9]:


# 4 生成日级表（含数据驱动日历 + 滞后特征）
daily = F.build_daily(tr)
daily = F.add_daily_lags(daily)

print("有效日（日有效观测 ≥40）:", len(daily))
print("推断出的休息日          :", int(daily["is_rest_day"].sum()))
print("低谷日（is_low_day）    :", int(daily["is_low_day"].sum()))
print("\nrest_ratio 分布:")
print(daily["rest_ratio"].describe().round(3).to_string())


# In[10]:


# 4.1 用 2021 年五一窗口看"官方日历"与"实际负荷"的错位
win = daily[(daily["date"] >= "2021-04-28") & (daily["date"] <= "2021-05-08")]
display(win[["date", "dow", "is_holiday", "d_mean", "ref_base",
             "rest_ratio", "is_rest_day", "rest_factor"]].round(3).to_string(index=False))


# **阶段解读**（这张表是后面"最大失效模式"的根源）：
# - 05-01 ~ 05-03 是真正的假期低负荷（`rest_ratio` 0.79 ~ 0.90）；
# - 05-04、05-05 官方仍标为假期，但 `rest_ratio ≈ 1.01` —— **实际是调休上班日**；
# - 而模型在预测期**看不到真值**，只能按"(月, 星期几) 的历史频率"外推，
#   结果假期首日折减不够（高估 5~14%）、调休上班日折减过头（低估 7~11%）。
# 
# 这就是报告里说的「休息日身份与折减幅度在预测期都不可观测」——
# **它不是一个可以靠调参解决的问题，而是数据可得性的边界**，因此后续用"消融实验"证明
# 连续折减比 `rest_ratio` 仍显著优于 0/1 的休息日标记，同时把这条写进局限与风险。

# ## 步骤 5　特征工程与 level-shape 分解
# 
# **为什么分解**：直接对 15 分钟序列回归，季节（月）× 星期 × 时刻 × 天气 × 检修五重效应叠在一起，
# 同一时刻的样本被切得很碎、样本利用率低。改成三段式：
# 
# ```
# y(t) = L(d) × S(d, slot) × (1 + r(t)) × M(t)
# ```
# 
# | 组件 | 谁来算 | 说明 |
# |---|---|---|
# | 日水平 `L(d)` | LightGBM 回归 | 目标不是绝对负荷，而是**比值** `日均负荷 / 同星期几基线`；比值天然吸收季节与星期效应 |
# | 日内形状 `S(d,slot)` | 统计量（非模型） | (月 × 日类型 × 时段) 分组稳健中位数，逐级回退，共 96 点轮廓 |
# | 乘性残差 `r(t)` | LightGBM 回归 | 目标 `y_base / (L×S) − 1`，吸收时段级波动 |
# | 检修 `M(t)` | 确定性 | 工单给定：全开 0 / 半开 0.51 |
# 
# **因果性**：所有滞后与滚动特征只使用预测时点**之前**的信息；预测 10 天时**递归回填**
# （算出预测值立刻写回序列供后续时点用），且训练与推理共用同一套构造代码 `features.RecursiveSlotFeatures`。

# In[11]:


# 5 特征集与形状轮廓
import predict as P

print("base 日级特征:", len(F.DAY_FEATS), "个")
print("最终采用（消融后）:", len(P.FINAL_DAY_FEATS), "个")
print("  新增:", sorted(set(P.FINAL_DAY_FEATS) - set(F.DAY_FEATS)))
print("  剔除:", sorted(set(F.DAY_FEATS) - set(P.FINAL_DAY_FEATS)))
print("\n残差级特征:", len(F.RESID_FEATS), "个")

prof = F.build_shape_profile(tr)
print("形状轮廓维度:", prof.shape, " 索引:", prof.index.names)


# **阶段解读**：最终日级特征 33 个 = base 31 个（滞后 L1/L2/L3/L7/L14/L28/L56/L364、极值滞后、同星期几基线、
# 滚动均值、日历、气象及衍生量、温度距平）+ 新增 `rest_ratio`、`rest_factor`（步骤 8 的消融结论证明这两个最有用）。
# 残差级 25 个特征用于刻画 15 分钟级的时段波动。
# 
# 形状轮廓不是"模型"而是**分组中位数**：这样 96 点曲线形状不会被少数异常日拉偏，
# 也让 `L(d)` 只需要回答"今天整体多高"这一个问题，任务被拆得更简单。

# ## 步骤 6　8 切点滚动回测（严格模拟真实预测场景）
# 
# **为什么这样设计**：项目最怕"用未来信息预测未来"。因此回测口径与真实场景完全一致：
# 
# - 训练数据截止 **T 日 00:00**（不含 T 日负荷）；
# - 用模型**递归预测 [T, T+9] 共 10 天、15 分钟粒度**；
# - 预测期的气象（附件 2）与工单（附件 3）是已知信息，日负荷水平由模型预测；
# - 8 个切点覆盖 2021-04 ~ 2021-08，含五一假期（04-30）、夏季高温（07-15/07-31）、月末（05-31/06-30/07-31）等不同工况。
# 
# **两套口径**：原始口径（含真值为 0 的停机点、含采集坏点）与清洗后口径（剔除停机点与异常点）。
# 后者才是与真实业务可比、可复现的精度。

# In[12]:


# 6 用最终特征集跑 8 切点回测
CUTS = ["2021-04-30", "2021-05-31", "2021-06-30", "2021-07-15",
        "2021-07-31", "2021-08-10", "2021-08-20", "2021-08-25"]

df_bt = F.decompose(pd.read_csv(DL.CACHE / "load.csv", parse_dates=["ts", "date"]).sort_values("ts"))

orig_feats = list(F.DAY_FEATS)
F.DAY_FEATS[:] = P.FINAL_DAY_FEATS      # 强制使用最终特征集
rows, preds = [], []
for cut in CUTS:
    r, p = BT.run_backtest(df_bt, cut)
    r["cut"] = cut
    rows.append(r)
    preds.append(p)
F.DAY_FEATS[:] = orig_feats             # 还原，避免影响后续单元

res = pd.DataFrame(rows)[["cut", "n", "n_zero", "hit0", "MAPE", "MAE", "RMSE", "sMAPE",
                          "R2", "n_clean", "MAPE_clean", "MAE_clean", "RMSE_clean", "R2_clean"]]
res.to_csv(C.ROOT / "analysis/results/backtest_metrics_final.csv", index=False)
pd.concat(preds).to_csv(C.ROOT / "analysis/results/backtest_predictions_final.csv", index=False)

display(res.round(4).to_string(index=False))
print("\n8 切点均值（清洗后）: MAPE=%.3f%%  MAE=%.0f kW  RMSE=%.0f kW  R2=%.4f" %
      (res["MAPE_clean"].mean(), res["MAE_clean"].mean(),
       res["RMSE_clean"].mean(), res["R2_clean"].mean()))


# **阶段解读**：
# - **8 切点平均 MAPE 3.303%、R² 0.869、MAE 7369 kW、RMSE 9171 kW**；中位 MAPE 2.42%，最好 1.64%，最差 6.33%；
# - **停机点命中率 hit0 = 100%**（8 个切点全部）—— 这是检修解耦设计的必然结果，不是"拟合得好"；
# - **2021-07-31 切点出现两个口径的巨大差异**（26.89% → 5.95%）：差异全部来自该窗口的采集坏点
#   （如 2021-08-09 04:30 负荷从 19 万骤降到 3.8 万、随后连续 12 点缺测）。不区分口径就会得出"模型崩了"的错误结论；
# - **2021-04-30 是清洗后最差的切点（6.33%）**，正是步骤 4 里五一调休那件事 —— 主要失效模式被数据定位清楚了。

# ## 步骤 7　基准模型对比（同窗口、同口径）
# 
# **为什么必须做**：MAPE 3.3% 单独看没有意义 —— 必须知道"不用模型、只用简单规则"能拿到多少。
# 因此选三个递进的基准：`Seasonal-7d`（上周同一时刻）、`Persistence-1d`（昨日同一时刻）、近 7 天同槽位中位数，
# 在同一窗口（2021-08-22 ~ 08-31，训练截止 08-21）与同一评估口径下比较。

# In[13]:


# 7 基准对比（脚本内部完成训练/预测/评估并打印对比表）
BM.main()
print()
display(pd.read_csv(C.RESULT_DIR / "benchmark_models.csv").round(4).to_string(index=False))


# **阶段解读**：模型 MAPE 1.47% / RMSE 4357，优于全部基准。相对最强的 `Seasonal-7d`：
# MAPE 再降 17%（1.78% → 1.47%），**RMSE 降低 44%**（7782 → 4357）。
# 
# 这两个指标一起看才有意义：MAPE 只反映"均值准不准"，RMSE 对尖峰更敏感 ——
# RMSE 大幅下降说明**曲线形状**（尤其是日内峰谷）拟合得更好，而不只是把全天水平猜对了。
# 另外两个基准的失效方式也印证了业务直觉：`Persistence-1d` 在周末/节假日后直接失效，
# "近 7 天同槽位中位数"几乎没有判别力（R² ≈ 0）。

# ## 步骤 8　特征消融：证明"该加什么、不该加什么"
# 
# **为什么做**：特征不是越多越好。项目里加了三类候选特征——疫情标记 `is_covid`、
# 0/1 休息日标记 `is_rest_day/is_low_day`、连续折减比 `rest_ratio/rest_factor`——
# 必须用同一套 8 切点回测逐个验证，而不是凭直觉。
# 
# > 该实验对多组特征配置各跑一遍完整 8 切点回测（约为单次回测的 7 倍），耗时较长，
# > 因此结果由 `analysis/src/ablation.py` 一次性生成并随包附上（`analysis/results/ablation_features.csv`，
# > 共 7 组配置）。下表摘录与「最终特征集」决策直接相关的 4 组。

# In[14]:


abl = pd.read_csv(C.RESULT_DIR / "ablation_features.csv")

# 完整记录 7 组；这里只取与最终特征集决策相关的 4 组
KEEP = ["base", "+covid", "+rest", "+rest_ratio"]
show = (abl[abl["配置"].isin(KEEP)]
        [["配置", "特征数", "MAPE均值", "MAPE中位", "MAE均值", "RMSE均值", "R2均值"]].copy())
show.columns = ["配置", "特征数", "MAPE 均值", "MAPE 中位", "MAE 均值", "RMSE 均值", "R² 均值"]

print("完整记录 %d 组配置，下表摘录 %d 组" % (len(abl), len(show)))
print(show.round(4).to_string(index=False))


# **阶段结论（三条，都可复现）**：
# 
# 1. **`+rest_ratio` 最优**：MAPE 3.303%（base 3.862%，降 14.5%），R² 0.869（base 0.802，升 0.067）。
# 2. **连续折减比优于 0/1 休息日标记**（`+rest` 单独只有 3.776%）—— 模型需要的是"今天比同星期几基准低多少"的**幅度**，
#    而不是"今天是不是休息日"这个**标签**。
# 3. **疫情 0/1 标记有害**：`+covid` 3.987% 比 base 更差，R² 从 0.802 掉到 0.785 ——
#    一个 0/1 标记让模型把"疫情特殊低负荷"和"普通休息日"混为一谈，污染了对常态形态的学习。
# 
# → 最终特征集 = **base + `rest_ratio` + `rest_factor`（33 个日级特征）**。

# ## 步骤 9　最终训练 + 未来 10 天预测
# 
# **做法**：用**全量历史**（2018-01-01 ~ 2021-08-31，1,331 个有效日）重新训练两个模型，
# 对 2021-09-01 ~ 09-10 做 **960 点递归预测**，输出每个点的分解中间量（`level_pred / shape / resid_pred / maint`）以便追溯。
# 
# 预测期的三个特殊性：
# 1. 气象用附件 2 的真实预报值（不是历史均值）；
# 2. 检修用附件 3 的真实工单（10 个点：4 个全开 → 0，6 个半开 → ×0.51）；
# 3. 日水平 `L(d)` 靠模型外推 —— 这也是误差的主要来源（见步骤 12 的局限）。

# In[15]:


# 9 最终训练 + 10 天预测（脚本内部：训练 → 递归预测 → 落 CSV → 日极值）
P.main()


# In[16]:


# 9.1 预测结果明细
fc = pd.read_csv(C.RESULT_DIR / "forecast_10d.csv", parse_dates=["ts", "date"])
print("forecast_10d.csv:", fc.shape)
display(fc.head(4))

print("\n预测期检修点:")
display(fc[fc["is_maint"] == 1][["ts", "state", "maint", "y_pred_base", "y_pred"]].to_string(index=False))

day = fc.groupby("date").agg(日均=("y_pred", "mean"), 最大=("y_pred", "max"),
                             最小=("y_pred", "min"), 检修点=("is_maint", "sum")).round(0)
display(day.to_string())


# **阶段解读**：
# - 预测期日均负荷 **22.2 万 ~ 23.5 万 kW**，与 8 月下旬基本持平；
# - 10 个检修点的输出是**确定性的**（全开点 `y_pred = 0`，半开点 = 潜在负荷 × 0.51），与工单完全一致；
# - 周末（09-04、09-05）日最大负荷比工作日均值低约 1.2 万 / 2.0 万 kW，符合"周末午后工业负荷回落"的规律；
# - 天气以多云/雷阵雨为主、最高气温 33~36 ℃，属初秋高温期，制冷负荷仍在支撑需求。

# ## 步骤 10　日最大 / 最小负荷及出现时刻
# 
# **为什么用两路方法**：任务书要求给出"日最大/最小值及出现时间"。
# 一条路是**序列法**（直接从 15 分钟预测里取极值，剔除检修点），另一条路是**独立极值模型**
# （4 个 LightGBM 分别回归日最大、日最小及其出现的时段序号）。两路互为交叉验证：
# 负荷量级一致 → 结果可信；出现时刻不一致 → 说明时刻判别能力有限，需谨慎解读。

# In[17]:


ext = pd.read_csv(C.RESULT_DIR / "daily_extremes.csv", parse_dates=["date"])
print("daily_extremes.csv:", ext.shape)
cols = ["date", "dow", "day_type", "series_max", "series_max_time",
        "series_min", "series_min_time", "model_max", "model_min", "model_max_time"]
display(ext[cols].to_string(index=False))

print("\n序列法日最大出现时刻分布:", ext["series_max_time"].str[-5:].value_counts().to_dict())
print("序列法日最小出现时刻分布:", ext["series_min_time"].str[-5:].value_counts().to_dict())


# **阶段解读**：
# - **日最大负荷 10 天全部落在 11:00**；日最小负荷落在 **04:30 ~ 05:45**（凌晨谷底段）；
# - 两路方法在**量级**上高度一致（最大负荷差 < 2.5%，最小负荷差 < 3%）；
# - 但**出现时刻**分歧明显：序列法给 11:00，极值模型的时段回归给 11:45 ~ 14:45。
#   原因是极值模型回归的是"时段序号"这一离散量，损失了曲线的细粒度信息 →
#   **报告与结论里统一以序列法为准**，并把"时刻判别力有限"写进局限，而不是把 11:00 说成精确到 15 分钟的结论。

# ## 步骤 11　可视化
# 
# 三张图分别回答三个问题：**回测准不准（切点维度）**、**误差长什么样（结构维度）**、**预测长什么样（结果维度）**。

# In[18]:


# 11 出图（四个出图函数分别生成 PNG 到 analysis/figures/）
MF.fig_backtest_overview()
MF.fig_error_analysis()
MF.fig_forecast_10d()
MF.fig_forecast_panels()

for name, title in [("fig_backtest_overview.png", "图 1　8 切点回测总览"),
                    ("fig_error_analysis.png", "图 2　误差结构分析"),
                    ("fig_forecast_10d.png", "图 3　未来 10 天预测与日极值")]:
    print(title)
    display(Image(filename=str(C.FIG_DIR / name), width=880))


# **读图要点**：
# 
# - **图 1（回测总览）**：上排是常规切点（08-10）与最难切点（07-31）的 10 天曲线 —— 常规切点几乎完全贴合，
#   07-31 的偏差集中在 08-02~08-07 的**系统性低估**；中排看出 8 个切点的日均可预测性差异；下排是原始口径与清洗后口径的 MAPE 对比，
#   一眼能看出 07-31 那根柱子（26.89% → 5.95%）说明"坏真值"对指标的影响有多大。
# - **图 2（误差结构）**：误差近似对称、无系统性偏移；按小时的 MAPE 呈"中间高、两端低"（傍晚 17~21 时最高）；
#   相对误差随负荷水平**单调下降**（峰段 1.36% 最准、谷底 8.56% 最差），而绝对误差在 20~25 万 kW 区间最小（4826 kW）。
#   这正是 MAPE 的固有特性，也提示低负荷时段需要更长预测视界。
# - **图 3（预测曲线）**：10 天 15 分钟曲线逐日叠加，检修停机处可见竖直缺口（确定性输出）；
#   左下是每日最大/最小负荷的两路对比，右下是极值出现时刻的分布 —— 直观印证步骤 10 的结论。

# ## 步骤 12　项目总结
# 
# ### 12.1 做了什么
# 
# | 环节 | 关键决策 | 依据 |
# |---|---|---|
# | 数据对齐 | 气象按日向下对齐、负荷缺口不插值 | 附件 2 是日尺度量；插值会造出虚假的日内曲线 |
# | 检修处理 | 折减**解耦**：`y_base = y / 0.51`（半开），全开置空 | 1,277 零值与工单一一对应、半开折减比中位 0.50 |
# | 异常处理 | 两层检测（稳健 z + 局部跌落），只置空不删行 | 抓出 1,270 个坏点（1.0%），2019 年最严重 |
# | 日历 | **数据驱动**推断休息日与折减比，弃用官方日历 | 调休上班日负荷无异、162 个实际休息日官方未登记 |
# | 建模 | level-shape 分解 `L×S×(1+r)×M`，日水平用**比值**回归 | 五重效应解耦，样本利用率与稳健性同时提升 |
# | 特征 | 33 个日级 + 25 个残差级，`rest_ratio` 为核心 | 8 切点消融实验逐组验证 |
# | 评估 | 8 切点递归回测 + 双口径 + 三个基准对比 | 严格模拟"训练截止 T 日 → 预测 10 天" |
# 
# ### 12.2 核心结论
# 
# 1. **精度**：8 切点平均 MAPE **3.303%**、R² **0.869**、MAE 7369 kW、RMSE 9171 kW；中位 MAPE 2.42%。
# 2. **优于全部基准**：同窗口 MAPE 1.47% vs Seasonal-7d 1.78%，**RMSE 低 44%**（形状拟合更好）。
# 3. **`rest_ratio` 是最有价值的特征**：MAPE 相比 base 降 14.5%；0/1 休息日标记收益有限、疫情标记反而有害。
# 4. **检修处理是"白送"的精度**：工单已知 → 停机点 100% 命中，且检修时段被排除在误差统计之外（真值为 0 时 MAPE 无定义）。
# 5. **最大失效模式是休息日外推**：2021-04-30 切点（五一）清洗后 MAPE 6.33%，假期首日高估 5~14%、调休上班日低估 7~11%。
# 
# ### 12.3 局限与改进方向
# 
# - **采集异常是精度头号杀手**：同一模型，坏真值能把 MAPE 从 5.95% 抬到 26.89% → 需上游加采集质量校验；
# - **日水平外推是最脆弱的一环**：oracle 实验（把日水平替换为真值）可把 07-31 窗口 MAPE 从 6.37% 降到 1.13%；
# - **递归误差累积**：第 10 天的滞后特征全部来自模型自身预测，10 天窗口尚可，20~30 天应改用直接多步预测；
# - **气象只有逐日粒度**：无法刻画"午后高温 → 负荷尖峰"的小时级效应，若能拿到逐小时气温还有提升空间；
# - **极值出现时刻判别力弱**：序列法与极值模型分歧明显，宜以"11:00 左右为日峰"作调度参考。
# 
# ### 12.4 使用建议
# 
# 结果供**调度分析与教学研究参考**，正式调度决策须由专业人员复核；
# 重点关注第 1~2 天预测（递归误差最小），并建议在预测窗内**每日滚动更新**（用当日实测刷新日水平模型），
# 以规避休息日误判这一主要风险；检修时段（工单已知）可直接采信。
# 
# ### 12.5 复现方式
# 
# ```bash
# # 在本目录（01_代码与结果）执行，逐条可复现本 Notebook 的全部结果
# python analysis/src/data_loader.py      # 主表 + 测试骨架      ~5 s
# python analysis/src/backtest_final.py   # 8 切点回测            ~55 s
# python analysis/src/benchmark.py        # 基准对比              ~8 s
# python analysis/src/ablation.py         # 特征消融（可选）       ~7 min
# python analysis/src/predict.py          # 最终预测 + 日极值      ~11 s
# python analysis/src/make_figures.py     # 出图                  ~2 s
# ```
# 
# 环境：Python 3.13.3 / pandas 3.1.2 / numpy 2.5.5 / lightgbm 4.7.0 / scikit-learn 1.9.1 / matplotlib 3.11.2；
# 随机种子 `20240915`，LightGBM `deterministic=True`、`num_threads=4`。

# In[19]:


# 12 交付清单体检：文件是否齐、行列数是否对
import os

checks = [
    ("analysis/results/forecast_10d.csv", (960, 17)),
    ("analysis/results/daily_extremes.csv", (10, 16)),
    ("analysis/results/backtest_metrics_final.csv", (8, 14)),
    ("analysis/results/benchmark_models.csv", (4, 6)),
    ("analysis/results/ablation_features.csv", (7, 16)),
]
print("%-46s %-12s %s" % ("文件", "实际 shape", "期望"))
for rel, exp in checks:
    p = ROOT / rel
    if p.exists():
        got = pd.read_csv(p).shape
        flag = "OK" if got == exp else "CHECK"
        print("%-46s %-12s %-10s %s" % (rel, got, exp, flag))
    else:
        print("%-46s %-12s %s" % (rel, "缺失", "Missing"))

print("\n图表:")
for f in sorted((C.FIG_DIR).glob("*.png")):
    print("  %-32s %6.1f KB" % (f.name, os.path.getsize(f) / 1024))

print("\n总行数统计: 预测 %d 行（10 天 × 96 点）" % len(pd.read_csv(ROOT / "analysis/results/forecast_10d.csv")))

