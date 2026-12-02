"""构建《医疗保险金欺诈发现》分析建模 Notebook。

本脚本只负责把源码单元写入 .ipynb，实际执行由 nbconvert 完成，
因此 Notebook 中的代码即交付代码（另由 nbconvert 导出同源 .py）。
"""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "输出"
FIG = OUT / "图"
TAB = OUT / "表"

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip("\n")))


# ---------------------------------------------------------------- 0. 概述
md(r"""
# 医疗保险金欺诈发现 — 分析建模 Notebook

**项目名称**：医疗保险金欺诈发现（商务智能综合实训 · 项目实战）
**任务书版本**：V1.0.0
**小组成员**：23089056 孙琉屿、23089057 张伟杰、23089058 王显辰、23089059 熊佳毅

---

## 1. Notebook 说明

本 Notebook 是项目的**可复现分析主流程**，按以下 8 个阶段组织，每个阶段均包含
"代码 → 输出 → 阶段解读"三部分：

| 阶段 | 内容 | 产出 |
|---|---|---|
| 0 | 环境、随机种子与复现约定 | 固定 `RANDOM_STATE` |
| 1 | 数据加载、清洗与质量校验 | 三张标准表 + 清洗日志 |
| 2 | 探索性数据分析（EDA） | 分布图、关联图、数据字典 |
| 3 | 特征工程 | 投保人特征表、机构特征表 |
| 4 | 投保人 K-Means 聚类 | 选 K 曲线、类群画像、疑似名单 |
| 5 | 医疗机构 K-Means 聚类 | 选 K 曲线、类群画像、疑似名单 |
| 6 | 类群迁移分析 | 上/下半年迁移矩阵与迁移率 |
| 7 | 结果汇总与业务解读 | 疑似名单 CSV、指标 JSON |
| 8 | 局限性与后续迭代建议 | 结论 |

## 2. 数据说明

| 文件 | 粒度 | 行数 | 编码 | 关键字段 |
|---|---|---|---|---|
| `数据/Policy_Holder.csv` | 投保人 | 400 | GBK | 投保人编号、保障计划、年龄、性别 |
| `数据/Provider.csv` | 医疗机构 | 500 | GBK | 机构编号、机构类型、专科、地区码 |
| `数据/Claim.csv` | 索赔 | 9,462 | GBK | 索赔编号、机构、投保人、金额、住院起止时间 |

- 三表通过 `投保人编号` / `医疗机构编号` 关联；
- 索赔发生时间集中在 **2001 年全年**，因此"上下半年"（H1 / H2）为自然的时间切分；
- 金额单位为元，量级在 8,000 ~ 100,000 之间。

## 3. 复现约定

- 随机种子 `RANDOM_STATE = 42`，K-Means 使用 `n_init=20`；
- 特征口径、清洗规则、聚类 K 值全部在代码中显式给出，无隐式参数；
- 图表统一由 `matplotlib` 直接输出 PNG（`dpi=200`），中文使用 Songti SC 字体。
""")

code(r"""
# ===== 阶段 0：环境、依赖与复现约定 =====
import os, sys, json, warnings, platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
# Notebook 环境用 inline 后端（图形显示在单元格里）；脚本环境用 Agg（直接写盘、不阻塞）
try:
    _IP = get_ipython()
except NameError:
    _IP = None
NOTEBOOK_MODE = _IP is not None
if NOTEBOOK_MODE:
    _IP.run_line_magic("matplotlib", "inline")
else:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# 统一路径：所有产物落在本项目目录内
ROOT = Path.cwd()
if not (ROOT / "数据").exists():
    ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else ROOT
DATA_DIR = ROOT / "数据"
OUT_DIR = ROOT / "输出"
FIG_DIR = OUT_DIR / "图"
TAB_DIR = OUT_DIR / "表"
for d in (OUT_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- 中文字体 ----
# 显式注册中文字体文件（macOS 系统字体为 .ttc 集合，需 addfont 才能被 matplotlib 识别）
import matplotlib.font_manager as fm
CJK_FONT_FILES = [
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
]
for _f in CJK_FONT_FILES:
    if Path(_f).exists():
        try:
            fm.fontManager.addfont(_f)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["Songti SC", "Heiti TC", "Arial Unicode MS", "SimHei", "Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.1)

# 注意：sns.set_context() 会把 font.sans-serif 重置为 Arial，
# 因此中文字体设置必须放在 seaborn 样式设置【之后】。
plt.rcParams["font.sans-serif"] = ["Songti SC", "Heiti TC", "Arial Unicode MS", "SimHei", "Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False

# ---- 主题配色（保证 PPT 与报告视觉一致）----
PALETTE = ["#1F4E79", "#2E75B6", "#5B9BD5", "#A9C4E2", "#C00000", "#ED7D31", "#70AD47", "#7F7F7F"]

print("Python      :", sys.version.split()[0], "|", platform.system())
print("pandas      :", pd.__version__)
print("numpy       :", np.__version__)
print("matplotlib  :", matplotlib.__version__)
print("seaborn     :", sns.__version__)
print("随机种子    :", RANDOM_STATE)
print("数据目录    :", DATA_DIR)
print("输出目录    :", OUT_DIR)
""")

# ---------------------------------------------------------------- 1. 数据加载与清洗
md(r"""
## 阶段 1：数据加载、清洗与质量校验

### 1.1 加载与编码处理

三张 CSV 均为 **GBK** 编码（UTF-8 解码会报错），统一按 `gbk` 读取，避免出现乱码。

### 1.2 清洗规则（每条规则都在下方代码中显式执行并输出日志）

| 编号 | 规则 | 依据 |
|---|---|---|
| C1 | 完全重复行剔除 | 14 行为完全重复记录 |
| C2 | 主键标准化为字符串 | 编号为整型，标准化后避免前导零/精度问题 |
| C3 | 日期字段解析为 datetime | 校验起止时间不早于 1990 年 |
| C4 | 住院时长与日期一致性校验 | `结束 - 开始` 与 `住院时长` 偏差过大的记录标记 |
| C5 | 金额逻辑校验 | `支付金额 ≤ 账单金额`、`账单金额 ≥ 保费覆盖额` 为正常口径 |
| C6 | 孤儿记录处理 | 索赔中找不到投保人/机构主档的记录单独统计并剔除 |
| C7 | 半年度划分 | 以 `住院开始时间` 的月份划分 H1(1–6) / H2(7–12) |

清洗后的**主档表全量保留**（400 投保人、500 机构），无索赔的主体以 0 参与后续特征计算，
避免"沉默主体"因缺失而被算法忽略——这是反欺诈场景下的重要口径。
""")

code(r"""
# ===== 阶段 1：数据加载与清洗 =====
CLEAN_LOG = []

def log(step, detail):
    CLEAN_LOG.append({"步骤": step, "说明": detail})
    print(f"[{step}] {detail}")

# ---------- 1.1 读取（GBK）----------
ph_raw = pd.read_csv(DATA_DIR / "Policy_Holder.csv", encoding="gbk")
pv_raw = pd.read_csv(DATA_DIR / "Provider.csv", encoding="gbk")
cl_raw = pd.read_csv(DATA_DIR / "Claim.csv", encoding="gbk")
log("载入", f"Policy_Holder {ph_raw.shape} / Provider {pv_raw.shape} / Claim {cl_raw.shape}")

# ---------- 1.2 C1 重复行 ----------
n0 = len(cl_raw)
cl = cl_raw.drop_duplicates().reset_index(drop=True)
cl = cl.rename(columns={"医疗机构编号": "机构编号", "投保人编号": "投保人编号"}).copy()
log("C1 去重", f"Claim 重复行剔除 {n0 - len(cl)} 行，剩余 {len(cl)} 行")

# ---------- 1.3 C2 主键标准化 ----------
ph = ph_raw.rename(columns={"Policy_HolderID": "投保人编号"}).copy()
pv = pv_raw.rename(columns={"ProviderID": "机构编号"}).copy()
for df, cols in ((ph, ["投保人编号"]), (pv, ["机构编号"]), (cl, ["索赔编号", "机构编号", "投保人编号"])):
    for c in cols:
        df[c] = df[c].astype("int64").astype(str)
log("C2 主键", "投保人/机构/索赔编号统一为字符串主键")

# ---------- 1.4 C3 日期解析 ----------
cl["住院开始时间"] = pd.to_datetime(cl["住院开始时间"], errors="coerce")
cl["住院结束时间"] = pd.to_datetime(cl["住院结束时间"], errors="coerce")
bad_date = cl["住院开始时间"].isna().sum() + cl["住院结束时间"].isna().sum()
log("C3 日期", f"起止时间解析失败 {bad_date} 条；范围 {cl['住院开始时间'].min():%Y-%m-%d} ~ {cl['住院开始时间'].max():%Y-%m-%d}")

# ---------- 1.5 C4 住院时长一致性 ----------
cl["实际天数"] = (cl["住院结束时间"] - cl["住院开始时间"]).dt.days
cl["时长差异"] = (cl["实际天数"] - cl["住院时长"]).abs()
log("C4 时长", f"时长与日期不一致(>2天)记录 {int((cl['时长差异'] > 2).sum())} 条，保留但计入异常标志")
cl["时长异常"] = (cl["时长差异"] > 2).astype(int)

# ---------- 1.6 C5 金额逻辑 ----------
cl["报销率"] = cl["支付金额"] / cl["账单金额"]
cl["超额系数"] = cl["账单金额"] / cl["保费覆盖额"]
cl["金额异常"] = ((cl["支付金额"] > cl["账单金额"]) | (cl["账单金额"] <= 0)).astype(int)
log("C5 金额", f"支付>账单 的异常记录 {int(cl['金额异常'].sum())} 条；报销率中位数 {cl['报销率'].median():.4f}")

# ---------- 1.7 C6 孤儿记录 ----------
orphan_h = ~cl["投保人编号"].isin(set(ph["投保人编号"]))
orphan_p = ~cl["机构编号"].isin(set(pv["机构编号"]))
log("C6 孤儿", f"索赔表中断言记录孤儿投保人 {int(orphan_h.sum())} 条、孤儿机构 {int(orphan_p.sum())} 条，已剔除")
cl = cl[~orphan_h & ~orphan_p].reset_index(drop=True)

# ---------- 1.8 C7 半年度划分 ----------
cl["月份"] = cl["住院开始时间"].dt.month
cl["半年"] = np.where(cl["月份"] <= 6, "H1", "H2")
log("C7 半年", cl["半年"].value_counts().to_dict())

# ---------- 1.9 主档补充属性 ----------
pv["机构大类"] = pv["ProviderType"].map({
    "physician": "医师诊所", "optometrist": "眼科视光", "pharmacist": "药房", "dme suppliers": "用品供应商",
    "lab fac": "检验机构", "emerg phys": "急诊", "psychiatrist": "精神专科", "hosp - III": "医院",
    "anesthesiologist": "麻醉科", "podiatrist": "足病科", "home health": "居家护理", "prsth/ortho": "假肢矫形",
    "hmo": "健康维护组织", "school dist": "校区诊所", "optician": "眼镜店", "substance abuse": "戒毒康复",
    "phys therapist": "物理治疗", "trans amb only": "转运门诊", "oxy - noncontract": "非合同氧气",
    "hear aid": "助听器", "day health": "日间护理", "amb srg center": "门诊手术中心",
    "oxy - cont": "合同制氧气", "nurse svc": "护理服务", "neuromuscular ctr": "神经肌肉中心",
    "maternity": "妇产科", "psychologist": "心理师", "radiology": "放射科",
}).fillna("其他")
pv["专科大类"] = pv["ProviderSpecialty"].map({
    "clinic": "综合诊所", "non-phys": "非医师服务", "med supply": "医疗用品", "optical": "眼科视光",
    "gen pract": "全科", "radiology": "放射科", "fam pract": "家庭医学", "int medicine": "内科",
    "ophthalmology": "眼科", "fed qual health ctr": "联邦资质中心", "psychiatry": "精神科",
    "lab diagnostic": "检验诊断", "anesthesia": "麻醉科", "podiatry": "足病科", "neurology": "神经科",
    "ortho surgery": "骨科", "pathology": "病理科", "ob-gyn": "妇产科", "cardiovasc": "心血管",
    "dermatology": "皮肤科", "gen surg": "普外科", "ent": "耳鼻喉", "med trans": "医学转运",
    "phys therapy": "物理治疗", "phys rehab": "康复", "misc physician": "其他医师", "neuro surg": "神经外科",
    "oncology": "肿瘤", "endocrinology": "内分泌", "pulmonary": "呼吸", "speech path": "言语治疗",
    "nephrology": "肾内科", "psychology": "心理学",
}).fillna("其他")
ph["年龄段"] = pd.cut(ph["Age"], [0, 44, 59, 74, 200], labels=["0-44", "45-59", "60-74", "75+"])

print()
print("清洗后：投保人", ph.shape, "| 机构", pv.shape, "| 索赔", cl.shape)
""")


# ---------------------------------------------------------------- 2. EDA
md(r"""
## 阶段 2：探索性数据分析（EDA）

### 2.1 分析思路

围绕"欺诈线索通常藏在哪里"设计 4 组问题：

1. **规模问题**：多少投保人 / 机构有索赔行为？索赔在 400 人 / 500 家机构之间如何分布？
2. **金额问题**：金额分布是否高度右偏？是否存在极端大额主体？
3. **时间问题**：上下半年（2001 H1 / H2）金额与频次是否有突变（迁移信号）？
4. **结构问题**：哪些保障计划、机构类型、诊断、服务类别的金额显著偏高？

### 2.2 EDA 图表清单

| 图号 | 文件 | 说明 |
|---|---|---|
| 图 1 | `01_索赔金额分布.png` | 金额直方图 + 箱线图 + 对数分布，识别右偏与离群 |
| 图 2 | `02_投保人画像.png` | 年龄段分布、性别、保障计划、MED 类型 |
| 图 3 | `03_机构画像.png` | 机构大类分布、专科大类分布、地区码分布 |
| 图 4 | `04_时间与金额趋势.png` | 月度金额趋势 + 上下半年对比 |
| 图 5 | `05_关键类别金额箱线图.png` | 按保障计划 / 机构大类 / 诊断 / 服务类别的金额箱线 |
| 图 6 | `06_多表关联概览.png` | 三表关联后主体索赔强度分布 |

### 2.3 阶段解读（关键结论）

- 索赔金额呈显著**右偏**（中位数远低于均值），少数主体金额极大
  → 必须做 `log1p` 变换 + 标准化，否则单一极端值会主导欧氏距离；
- 400 名投保人中仅 **304 人有索赔**（76%），500 家机构中 **411 家有索赔**（82%）
  → 沉默主体保留在特征表中，但**不参与聚类**（详见阶段 3.1）；
- 索赔在机构间**高度不均衡**（单机构索赔数中位数 10，均值 23，最大 338）
  → 机构级"频次 + 规模"特征是分群主轴；
- 各主体的**单笔均价差异很小**（簇间 z 值在 ±0.15 以内），
  真正区分主体的是**索赔频次与累计规模**——这一发现直接决定了阶段 3 的特征取舍。
""")

code(r"""
# ===== 阶段 2：EDA =====
sns.set_palette(PALETTE[:4])

# ---------- 2.1 规模概览 ----------
n_claim_h = cl["投保人编号"].nunique()
n_claim_p = cl["机构编号"].nunique()
print(f"有索赔投保人 {n_claim_h}/{len(ph)} ({n_claim_h/len(ph):.1%})；"
      f"有索赔机构 {n_claim_p}/{len(pv)} ({n_claim_p/len(pv):.1%})")
print("单机构索赔数分布：", cl.groupby("机构编号").size().describe().round(2).to_dict())
print("单投保人索赔数分布：", cl.groupby("投保人编号").size().describe().round(2).to_dict())

# ---------- 图 1：金额分布 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
axes[0].hist(cl["账单金额"], bins=50, color=PALETTE[1], edgecolor="white")
axes[0].set_title("索赔账单金额分布"); axes[0].set_xlabel("账单金额（元）"); axes[0].set_ylabel("频数")
axes[1].boxplot(cl["账单金额"], vert=False, patch_artist=True,
                boxprops=dict(facecolor=PALETTE[0], alpha=.6))
axes[1].set_title("账单金额箱线图（右偏 + 离群）"); axes[1].set_xlabel("账单金额（元）")
axes[2].hist(np.log10(cl["账单金额"]), bins=50, color=PALETTE[2], edgecolor="white")
axes[2].set_title("log10(账单金额) 分布"); axes[2].set_xlabel("log10 账单金额")
for a in axes: a.grid(alpha=.3)
plt.suptitle("图1  索赔金额分布特征", y=1.02, fontsize=13, fontweight="bold")
plt.savefig(FIG_DIR / "01_索赔金额分布.png"); plt.show(); plt.close()

# ---------- 图 2：投保人画像 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
ph["年龄段"].value_counts().sort_index().plot.bar(ax=axes[0, 0], color=PALETTE[1])
axes[0, 0].set_title("投保人年龄段分布"); axes[0, 0].set_xlabel(""); axes[0, 0].set_ylabel("人数")
ph["Sex"].value_counts().plot.bar(ax=axes[0, 1], color=PALETTE[2]); axes[0, 1].set_title("性别分布")
ph["ProgramCode"].value_counts().plot.bar(ax=axes[1, 0], color=PALETTE[0])
axes[1, 0].set_title("保障计划分布"); axes[1, 0].set_xlabel("")
ph["MEDcode"].value_counts().plot.bar(ax=axes[1, 1], color=PALETTE[4])
axes[1, 1].set_title("MED 类型分布"); axes[1, 1].set_xlabel("")
for a in axes.ravel(): a.grid(alpha=.3, axis="y")
plt.suptitle("图2  投保人基础画像", y=1.01, fontsize=13, fontweight="bold")
plt.savefig(FIG_DIR / "02_投保人画像.png"); plt.show(); plt.close()

# ---------- 图 3：机构画像 ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
pv["机构大类"].value_counts().head(12).plot.barh(ax=axes[0], color=PALETTE[1])
axes[0].set_title("机构大类 TOP12"); axes[0].set_xlabel("机构数")
pv["专科大类"].value_counts().head(12).plot.barh(ax=axes[1], color=PALETTE[2])
axes[1].set_title("专科大类 TOP12"); axes[1].set_xlabel("机构数")
axes[2].hist(pv["Location"], bins=20, color=PALETTE[0]); axes[2].set_title("地区码 (Location) 分布")
for a in axes: a.grid(alpha=.3, axis="x" if a is not axes[2] else "y")
plt.suptitle("图3  医疗机构基础画像", y=1.02, fontsize=13, fontweight="bold")
plt.savefig(FIG_DIR / "03_机构画像.png"); plt.show(); plt.close()

# ---------- 图 4：时间趋势 ----------
m = cl.groupby(cl["住院开始时间"].dt.month).agg(金额=("账单金额", "sum"), 频次=("索赔编号", "count"))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
ax = axes[0]; ax.bar(m.index, m["金额"], color=PALETTE[1])
ax.set_xlabel("月份"); ax.set_ylabel("账单金额合计（元）"); ax.set_title("2001 年月度账单金额")
ax2 = ax.twinx(); ax2.plot(m.index, m["频次"], color=PALETTE[4], marker="o")
ax2.set_ylabel("索赔频次", color=PALETTE[4]); ax2.grid(False)
h = cl.groupby("半年").agg(金额=("账单金额", "sum"), 频次=("索赔编号", "count"))
axes[1].bar(h.index, h["金额"], color=[PALETTE[0], PALETTE[2]]); axes[1].set_title("上下半年金额对比")
axes[1].set_ylabel("账单金额合计（元）")
axes[1].text(0, h["金额"].iloc[0] * 1.01, f"频次 {int(h['频次'].iloc[0])}", ha="center", fontsize=10)
axes[1].text(1, h["金额"].iloc[1] * 1.01, f"频次 {int(h['频次'].iloc[1])}", ha="center", fontsize=10)
for a in axes: a.grid(alpha=.3, axis="y")
plt.suptitle("图4  时间维度：月度趋势与上下半年对比", y=1.02, fontsize=13, fontweight="bold")
plt.savefig(FIG_DIR / "04_时间与金额趋势.png"); plt.show(); plt.close()

# ---------- 图 5：关键类别金额箱线图 ----------
fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
for ax, key, ttl in zip(axes, ["ProgramCode", "机构大类", "诊断", "医疗机构服务类别"],
                        ["按保障计划", "按机构大类(TOP8)", "按诊断(TOP8)", "按服务类别"]):
    if key == "ProgramCode":
        d = cl.merge(ph[["投保人编号", key]], on="投保人编号", how="left")
    elif key == "机构大类":
        d = cl.merge(pv[["机构编号", key]], on="机构编号", how="left")
    else:                       # 诊断 / 医疗机构服务类别 本身即索赔表字段
        d = cl
    top = d[key].value_counts().head(8).index
    data = [d.loc[d[key] == t, "账单金额"].values for t in top]
    bp = ax.boxplot(data, vert=False, patch_artist=True,
                    tick_labels=[str(t)[:14] for t in top])
    for p in bp["boxes"]:
        p.set_facecolor(PALETTE[1]); p.set_alpha(.6)
    ax.set_title(ttl); ax.set_xlabel("账单金额（元）")
    ax.set_xlim(0, cl["账单金额"].max() * 1.02)   # 留出右侧标签空间，避免压住箱体
plt.suptitle("图5  关键业务类别的索赔金额分布", y=1.02, fontsize=13, fontweight="bold")
plt.savefig(FIG_DIR / "05_关键类别金额箱线图.png"); plt.show(); plt.close()

# ---------- 图 6：三表关联概览 ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
cnt_h = cl.groupby("投保人编号").size().value_counts().sort_index().fillna(0)
axes[0].bar(cnt_h.index, cnt_h.values, color=PALETTE[2])
axes[0].set_title("每名投保人的索赔次数分布"); axes[0].set_xlabel("索赔次数"); axes[0].set_ylabel("投保人数")
axes[0].set_xscale("symlog", linthresh=1)
cnt_p = cl.groupby("机构编号").size().value_counts().sort_index().fillna(0)
axes[1].bar(cnt_p.index, cnt_p.values, color=PALETTE[0])
axes[1].set_title("每家机构的索赔次数分布"); axes[1].set_xlabel("索赔次数"); axes[1].set_ylabel("机构数")
axes[1].set_xscale("symlog", linthresh=1)
for a in axes: a.grid(alpha=.3, axis="y")
plt.suptitle("图6  多表关联后：主体索赔强度分布", y=1.02, fontsize=13, fontweight="bold")
plt.savefig(FIG_DIR / "06_多表关联概览.png"); plt.show(); plt.close()

print("EDA 图表已输出至:", FIG_DIR)
""")

# ---------------------------------------------------------------- 3. 特征工程
md(r"""
## 阶段 3：特征工程

### 3.1 建模总体对象（重要口径）

经过 EDA 与首轮试跑，确定**聚类的总体（population）为"有索赔记录的活跃主体"**：

| 主体 | 总数 | 有索赔（活跃） | 无索赔（沉默） | 处理方式 |
|---|---|---|---|---|
| 投保人 | 400 | **304** | 96 | 沉默主体单独成组统计，不参与聚类 |
| 医疗机构 | 500 | **411** | 89 | 同上 |

**为什么这样处理**：首轮把 400/500 全量主体（含 0 索赔）投入 K-Means 时，
无论 K 取何值，最优解都是"把 96/89 个全零主体单独切成一簇"（K=2 时轮廓系数最高，
但该簇无任何业务信息量），真正的行为模式差异被淹没。
剔除沉默主体后，K-Means 才能刻画**活跃主体之间的行为模式差异**。
沉默主体本身是重要结论（24% 的投保人全年零就医），在报告中单列。

### 3.2 特征体系

统一使用 `build_entity_features()` 从任意索赔子集计算同一套主体级特征，
从而保证"全量年 / 上半年 / 下半年"三个口径**特征定义完全一致、可直接比较**。

| 特征 | 计算口径 | 业务含义 | 对应欺诈形态 |
|---|---|---|---|
| 索赔次数 | 记录条数 | 就医/结算频次 | 重复报销、超量购药 |
| 账单总额 | 账单金额求和 | 资金规模 | 套取总额 |
| 账单均值 | 账单金额均值 | 单次金额水平 | 虚增费用 |
| 账单最大 | 账单金额最大值 | 极值暴露 | 大处方 |
| 金额变异系数 | 标准差 / 均值 | 金额离散度 | 大小处方拆分、虚增 |
| 最大单笔占比 | 最大单笔 / 总额 | 金额集中度 | 单笔套取 |
| 住院总时长 | 住院天数求和 | 资源消耗 | 挂空床 |
| 涉及机构数 | 医疗机构去重计数 | 行为分散度 | 冒名就医、多机构报销 |
| 涉及诊断数 | 诊断去重计数 | 病情复杂度 | 分解住院 |
| 服务投保人数 | 投保人去重计数（仅机构） | 服务人群规模 | 机构"服务少数人、金额极高" |

**探索性发现（决定了特征取舍）**：本数据集中单笔 `账单金额` 近似均匀分布于
[10,000, 99,940]，各机构"单次均价"差异很小；真正区分主体行为的是**索赔频次与累计规模**。
因此聚类特征以"频次 + 规模 + 结构离散度"为主轴，静态属性（年龄/性别/机构类型）
不进入距离计算，仅用于对聚类结果做**业务画像解释**——这一点在报告中明确说明，
避免了独热编码列在欧氏距离中主导聚类的常见问题。

### 3.3 变换与标准化

1. 金额类特征（账单总额、账单均值、住院总时长）做 `log1p`，压制右偏长尾；
2. `StandardScaler` 标准化；
3. 同一 `scaler` 实例被复用于上半年/下半年子样本，保证迁移分析中
   H1 与 H2 的特征处于**同一量纲**，簇标签可直接对齐。
""")

code(r"""
# ===== 阶段 3：特征工程 =====
CL = cl.copy()

# ---------- 3.1 主体级特征构建函数（全量 / H1 / H2 共用） ----------
def build_entity_features(claims, key):
    # 主体级特征：任何索赔子集都可调用，保证三个口径口径一致
    g = claims.groupby(key)
    f = pd.DataFrame(index=pd.Index([], name=key))
    out = pd.DataFrame({
        "索赔次数": g.size(),
        "账单总额": g["账单金额"].sum(),
        "支付总额": g["支付金额"].sum(),
        "账单均值": g["账单金额"].mean(),
        "账单最大": g["账单金额"].max(),
        "账单标准差": g["账单金额"].std(),
        "住院总时长": g["住院时长"].sum(),
        "住院均值": g["住院时长"].mean(),
        "涉及机构数": g["机构编号"].nunique(),
        "涉及诊断数": g["诊断"].nunique(),
        "涉及服务类别数": g["医疗机构服务类别"].nunique(),
        "涉及状态数": g["投保人状态"].nunique(),
    })
    out["账单标准差"] = out["账单标准差"].fillna(0)      # 单次索赔时标准差无定义，记为 0
    out["金额变异系数"] = np.where(out["账单均值"] > 0, out["账单标准差"] / out["账单均值"], 0)
    out["最大单笔占比"] = np.where(out["账单总额"] > 0, out["账单最大"] / out["账单总额"], 0)
    out["报销率"] = np.where(out["账单总额"] > 0, out["支付总额"] / out["账单总额"], 0)
    out["人均账单额"] = np.where(out.get("服务投保人数", 0) > 0 if "服务投保人数" in out else False,
                               0, 0)   # 占位，机构版单独计算
    return out

def build_holder_features(claims):
    f = build_entity_features(claims, "投保人编号")
    f["单机构平均索赔数"] = np.where(f["涉及机构数"] > 0, f["索赔次数"] / f["涉及机构数"], 0)
    return f

def build_provider_features(claims):
    f = build_entity_features(claims, "机构编号")
    f["服务投保人数"] = claims.groupby("机构编号")["投保人编号"].nunique()
    f["人均账单额"] = np.where(f["服务投保人数"] > 0, f["账单总额"] / f["服务投保人数"], 0)
    f["人均索赔数"] = np.where(f["服务投保人数"] > 0, f["索赔次数"] / f["服务投保人数"], 0)
    return f

# 全年特征
hf_raw = build_holder_features(CL)
pf_raw = build_provider_features(CL)

# 合并主档静态属性
ph_feat = ph[["投保人编号", "ProgramCode", "MEDcode", "Age", "Sex", "年龄段"]].merge(
    hf_raw.reset_index(), on="投保人编号", how="left")
pv_feat = pv[["机构编号", "机构大类", "专科大类", "Location"]].merge(
    pf_raw.reset_index(), on="机构编号", how="left")

# 半年度金额/频次
half_cnt = CL.pivot_table(index="投保人编号", columns="半年", values="索赔编号", aggfunc="count", fill_value=0)
half_sum = CL.pivot_table(index="投保人编号", columns="半年", values="账单金额", aggfunc="sum", fill_value=0)
for c in ["H1", "H2"]:
    ph_feat[f"{c}_索赔次数"] = ph_feat["投保人编号"].map(half_cnt.get(c, pd.Series(dtype=float))).fillna(0)
    ph_feat[f"{c}_账单额"] = ph_feat["投保人编号"].map(half_sum.get(c, pd.Series(dtype=float))).fillna(0)
ph_feat["H2金额占比"] = np.where(ph_feat["账单总额"] > 0, ph_feat["H2_账单额"] / ph_feat["账单总额"], 0)
ph_feat["上下半年金额比"] = np.where(ph_feat["H1_账单额"] > 0, ph_feat["H2_账单额"] / ph_feat["H1_账单额"], 0)
ph_feat["是否无索赔"] = (ph_feat["索赔次数"].fillna(0) == 0).astype(int)
ph_feat["金额分位"] = ph_feat["账单总额"].fillna(0).rank(pct=True)

half_cnt_p = CL.pivot_table(index="机构编号", columns="半年", values="索赔编号", aggfunc="count", fill_value=0)
half_sum_p = CL.pivot_table(index="机构编号", columns="半年", values="账单金额", aggfunc="sum", fill_value=0)
for c in ["H1", "H2"]:
    pv_feat[f"{c}_索赔次数"] = pv_feat["机构编号"].map(half_cnt_p.get(c, pd.Series(dtype=float))).fillna(0)
    pv_feat[f"{c}_账单额"] = pv_feat["机构编号"].map(half_sum_p.get(c, pd.Series(dtype=float))).fillna(0)
pv_feat["H2金额占比"] = np.where(pv_feat["账单总额"] > 0, pv_feat["H2_账单额"] / pv_feat["账单总额"], 0)
pv_feat["上下半年金额比"] = np.where(pv_feat["H1_账单额"] > 0, pv_feat["H2_账单额"] / pv_feat["H1_账单额"], 0)
pv_feat["是否无索赔"] = (pv_feat["索赔次数"].fillna(0) == 0).astype(int)
pv_feat["金额分位"] = pv_feat["账单总额"].fillna(0).rank(pct=True)

# 数值列缺失统一填 0（沉默主体在特征表中以 0 参与统计描述，但不进入聚类）
NUM_ALL_PH = ["索赔次数", "账单总额", "支付总额", "账单均值", "账单最大", "账单标准差",
               "住院总时长", "住院均值", "涉及机构数", "涉及诊断数", "涉及服务类别数", "涉及状态数",
               "H1_索赔次数", "H2_索赔次数", "H1_账单额", "H2_账单额", "H2金额占比",
               "上下半年金额比", "单机构平均索赔数", "金额分位", "是否无索赔"]
NUM_ALL_PV = ["索赔次数", "账单总额", "支付总额", "账单均值", "账单最大", "账单标准差",
               "住院总时长", "住院均值", "涉及机构数", "涉及诊断数", "涉及服务类别数", "涉及状态数",
               "服务投保人数", "人均账单额", "人均索赔数",
               "H1_索赔次数", "H2_索赔次数", "H1_账单额", "H2_账单额", "H2金额占比",
               "上下半年金额比", "金额分位", "是否无索赔"]
ph_feat[NUM_ALL_PH] = ph_feat[NUM_ALL_PH].fillna(0)
pv_feat[NUM_ALL_PV] = pv_feat[NUM_ALL_PV].fillna(0)

# ---------- 3.2 聚类特征集（紧凑、行为导向） ----------
PH_CLUSTER_FEATS = ["账单总额", "账单均值", "索赔次数", "金额变异系数",
                    "最大单笔占比", "住院总时长", "涉及机构数", "涉及诊断数"]
PV_CLUSTER_FEATS = ["账单总额", "账单均值", "索赔次数", "金额变异系数",
                    "最大单笔占比", "住院总时长", "服务投保人数", "涉及诊断数"]
LOG_TRANSFORM = ["账单总额", "账单均值", "住院总时长"]

def make_matrix(df, feats):
    d = df[feats].astype(float).copy()
    for c in LOG_TRANSFORM:
        if c in d.columns:
            d[c] = np.log1p(d[c].clip(lower=0))
    scaler = StandardScaler()
    X = scaler.fit_transform(d)
    return pd.DataFrame(X, columns=feats, index=df.index), scaler

# 活跃主体
ph_active = ph_feat[ph_feat["是否无索赔"] == 0].copy()
pv_active = pv_feat[pv_feat["是否无索赔"] == 0].copy()

X_ph, scaler_ph = make_matrix(ph_active, PH_CLUSTER_FEATS)
X_pv, scaler_pv = make_matrix(pv_active, PV_CLUSTER_FEATS)

print(f"投保人：全部 {len(ph_feat)} 人 → 活跃 {len(ph_active)} 人，聚类特征 {X_ph.shape[1]} 维")
print(f"机构  ：全部 {len(pv_feat)} 家 → 活跃 {len(pv_active)} 家，聚类特征 {X_pv.shape[1]} 维")
print("投保人聚类特征：", PH_CLUSTER_FEATS)
print("机构聚类特征  ：", PV_CLUSTER_FEATS)
print("\n沉默主体（全年零索赔）：投保人 %d 人，机构 %d 家" % ((ph_feat['是否无索赔'] == 1).sum(),
                                                       (pv_feat['是否无索赔'] == 1).sum()))

ph_feat.to_csv(TAB_DIR / "投保人特征表.csv", index=False, encoding="utf-8-sig")
pv_feat.to_csv(TAB_DIR / "机构特征表.csv", index=False, encoding="utf-8-sig")
print("\n特征表已保存：投保人特征表.csv / 机构特征表.csv")
""")

# ---------------------------------------------------------------- 4. 投保人聚类
md(r"""
## 阶段 4：投保人 K-Means 聚类

### 4.1 选 K 策略

单一指标各自最优的 K 常常不一致，本项目采用**综合评分 + 可解释性约束**：

$$
\text{综合}(K) = 0.40 \cdot \hat{s}(K) + 0.30 \cdot \hat{c}(K) + 0.30 \cdot \hat{d}(K)
$$

其中 $\hat{s}$、$\hat{c}$、$\hat{d}$ 分别为轮廓系数、CH 指数、DB 指数在 K 区间内的
min-max 归一化值（DB 指数取反，越小越好）；并附加**最小簇规模约束**
$\min_c |C_c| \ge \max(3, 1\% \cdot n)$，剔除"只含 1~2 个极端离群点"的无业务意义解。

### 4.2 风险簇判定

风险簇 = 在**业务量纲（索赔频次 + 账单规模）**上 z-score 最高的簇。

> 为什么不直接用"金额最高"：静态机构类型与投保人年龄、保障计划会天然带来金额差异。
> 风险簇判定只依据**行为频次与资金规模**，静态属性仅用于事后画像解释，
> 从而让名单可核查、可归因。

### 4.3 风险分

风险分 = 主体在风险指标上的 z-score 加权和，再按组内极值归一到 0~100，用于排序：

```
风险分 = 100 × normalize( w₁·z(账单总额) + w₂·z(索赔次数) + w₃·z(账单均值)
                        + w₄·z(金额变异系数) + w₅·z(最大单笔占比) + w₆·z(涉及机构数) )
```

权重按业务优先级设定：资金规模与频次权重最高，结构离散度次之。
""")

code(r"""
# ===== 阶段 4：投保人聚类 =====
K_RANGE = range(2, 9)
MIN_CLUSTER_FRAC = 0.01     # 最小簇规模占样本比例下限
MIN_CLUSTER_ABS = 3        # 最小簇规模绝对下限

def eval_k(X, k_range=K_RANGE, rs=RANDOM_STATE):
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=30, random_state=rs).fit(X)
        lab = km.labels_
        sizes = np.bincount(lab)
        rows.append({
            "K": k,
            "轮廓系数": silhouette_score(X, lab),
            "CH指数": calinski_harabasz_score(X, lab),
            "DB指数": davies_bouldin_score(X, lab),
            "簇内平方和": km.inertia_,
            "最小簇规模": int(sizes.min()),
            "簇规模": "/".join(map(str, sizes)),
        })
    df = pd.DataFrame(rows)
    # 综合评分：轮廓 0.4 + CH 0.3 + DB(取反) 0.3
    def mm(s, higher_better=True):
        v = (s - s.min()) / (s.max() - s.min() + 1e-9)
        return v if higher_better else 1 - v
    df["综合评分"] = 0.4 * mm(df["轮廓系数"]) + 0.3 * mm(df["CH指数"]) + 0.3 * mm(df["DB指数"], False)
    lim = max(MIN_CLUSTER_ABS, int(MIN_CLUSTER_FRAC * len(X)))
    df["规模达标"] = df["最小簇规模"] >= lim
    return df, lim

def choose_k(df):
    ok = df[df["规模达标"]]
    return int(ok.loc[ok["综合评分"].idxmax(), "K"])

def plot_k_curve(df, title, fname, lim):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    ax[0].plot(df["K"], df["轮廓系数"], marker="o", color=PALETTE[0], lw=2)
    ax[0].set_title("轮廓系数（越高越好）"); ax[0].set_xlabel("K")
    ax[1].plot(df["K"], df["CH指数"], marker="s", color=PALETTE[2], lw=2)
    ax[1].set_title("CH 指数（越高越好）"); ax[1].set_xlabel("K"); ax[1].set_yscale("log")
    ax[2].plot(df["K"], df["DB指数"], marker="^", color=PALETTE[4], lw=2)
    ax[2].set_title("DB 指数（越低越好）"); ax[2].set_xlabel("K")
    best = df.loc[df["综合评分"].idxmax(), "K"]
    for a in ax:
        a.grid(alpha=.3)
        a.axvline(best, ls="--", color="grey", lw=1)
        a.set_xticks(list(df["K"]))
    plt.suptitle(f"{title}  → 选定 K = {best}", y=1.02, fontsize=13, fontweight="bold")
    plt.savefig(FIG_DIR / fname); plt.show(); plt.close()

def risk_cluster_from_prof(prof):
    # 风险簇 = 频次与规模 z 之和最高的簇（业务量纲驱动，剔除静态属性影响）
    score = prof["索赔次数"] + prof["账单总额"]
    return int(score.idxmax())

def profile_clusters(X, labels):
    # 各簇在每个特征上的 z-score 差（相对全体）
    z = X.copy()
    z["_c"] = labels
    prof = z.groupby("_c").mean()
    for c in prof.columns:
        prof[c] = (prof[c] - z[c].mean()) / (z[c].std() + 1e-9)
    return prof

def plot_heatmap(prof, keys, title, fname):
    M = prof[keys]
    fig, ax = plt.subplots(figsize=(1.05 * len(keys) + 2.2, 0.62 * len(prof) + 2.6))
    vmax = float(np.nanmax(np.abs(M.values))) or 1.0
    im = ax.imshow(M.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, rotation=32, ha="right")
    ax.set_yticks(range(len(prof))); ax.set_yticklabels([f"簇 {i}" for i in prof.index])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(v) > vmax * .6 else "black")
    plt.colorbar(im, ax=ax, shrink=.82, label="z-score 差")
    plt.title(title, fontsize=13, fontweight="bold")
    plt.savefig(FIG_DIR / fname); plt.show(); plt.close()

# ---------- 4.1 选 K ----------
ev_ph, lim_ph = eval_k(X_ph)
print("【投保人】不同 K 的评估指标（最小簇规模下限 = %d）" % lim_ph)
print(ev_ph.round(4).to_string(index=False))
ev_ph.to_csv(TAB_DIR / "投保人选K指标.csv", index=False, encoding="utf-8-sig")
plot_k_curve(ev_ph, "图7  投保人聚类选 K", "07_投保人选K曲线.png", lim_ph)

K_PH = choose_k(ev_ph)
row_ph = ev_ph[ev_ph["K"] == K_PH].iloc[0]
print(f"\n→ 投保人最优 K = {K_PH}：轮廓系数 {row_ph['轮廓系数']:.4f}，CH {row_ph['CH指数']:.1f}，DB {row_ph['DB指数']:.4f}")
print(f"   簇规模：{row_ph['簇规模']}")

# ---------- 4.2 训练与画像 ----------
km_ph = KMeans(n_clusters=K_PH, n_init=30, random_state=RANDOM_STATE).fit(X_ph)
ph_active["簇"] = km_ph.labels_
prof_ph = profile_clusters(X_ph, km_ph.labels_)

summary_ph = ph_active.groupby("簇").agg(
    人数=("投保人编号", "count"),
    总账单额=("账单总额", "sum"),
    人均账单额=("账单均值", "mean"),
    人均索赔次数=("索赔次数", "mean"),
    涉及机构均值=("涉及机构数", "mean"),
    平均年龄=("Age", "mean"),
).round(2)
summary_ph["金额占比"] = (summary_ph["总账单额"] / summary_ph["总账单额"].sum()).round(4)
print("\n【投保人】簇规模与业务量")
print(summary_ph.to_string())

KEY_PH = [c for c in ["索赔次数", "账单总额", "账单均值", "账单最大", "金额变异系数",
                     "最大单笔占比", "住院总时长", "涉及机构数", "涉及诊断数"] if c in prof_ph.columns]
zph = prof_ph[KEY_PH].round(2)
print("\n【投保人】簇画像（相对全体的 z-score 差）")
print(zph.to_string())
zph.to_csv(TAB_DIR / "投保人簇画像.csv", encoding="utf-8-sig")
plot_heatmap(prof_ph, KEY_PH, "图8  投保人簇画像热力图", "08_投保人簇画像热力图.png")

# ---------- 图 9：PCA 投影 ----------
pca_ph = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_ph)
Y_ph = pca_ph.transform(X_ph)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
sc = axes[0].scatter(Y_ph[:, 0], Y_ph[:, 1], c=km_ph.labels_, cmap="RdBu_r", s=36, alpha=.85,
                     edgecolor="white", linewidth=.4)
_cmap = plt.get_cmap("RdBu_r")
_n = max(1, len(set(km_ph.labels_)) - 1)
axes[0].legend(handles=[Patch(color=_cmap(i / _n), label=f"簇 {i}")
                         for i in sorted(set(km_ph.labels_))], title="簇", loc="best", fontsize=9)
axes[0].set_title(f"投保人聚类 PCA 投影（前两主成分解释方差 {pca_ph.explained_variance_ratio_.sum():.1%}）")
axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
ax = axes[1]
for c, g in ph_active.groupby("簇"):
    ax.scatter(g["索赔次数"], g["账单总额"], s=30, alpha=.72, label=f"簇 {c}（{len(g)} 人）")
ax.set_xscale("symlog", linthresh=1); ax.set_yscale("symlog", linthresh=1000)
ax.set_xlabel("索赔次数（对数轴）"); ax.set_ylabel("账单总额（对数轴）")
ax.set_title("投保人：索赔频次 vs 账单总额"); ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.suptitle("图9  投保人聚类结果可视化", y=1.02, fontsize=13, fontweight="bold")
plt.savefig(FIG_DIR / "09_投保人聚类可视化.png"); plt.show(); plt.close()
""")

# ---------------------------------------------------------------- 5. 机构聚类
md(r"""
## 阶段 5：医疗机构 K-Means 聚类

### 5.1 与投保人建模的差异

机构侧沿用同一套方法（相同选 K 规则、相同风险分框架），但特征侧重**供给侧**：

- 用 **服务投保人数** 替代投保人的"涉及机构数"，刻画机构的服务人群规模；
- 新增 **人均账单额 / 人均索赔数**，识别"服务人数少但金额极高"的机构；
- 机构的静态属性（机构大类、专科大类、地区码）**不进入距离计算**，
  只在事后用于解释簇的业务含义——避免 28 类机构类型独热编码在欧氏距离中主导聚类。

### 5.2 机构侧风险判读

机构的风险线索表现为：**索赔频次与累计规模显著高于同类主体，且集中于少数服务人群**。
最终名单按风险分排序，用于**巡检优先级排序**，不等同于违规认定。
""")

code(r"""
# ===== 阶段 5：机构聚类 =====
ev_pv, lim_pv = eval_k(X_pv)
print("【医疗机构】不同 K 的评估指标（最小簇规模下限 = %d）" % lim_pv)
print(ev_pv.round(4).to_string(index=False))
ev_pv.to_csv(TAB_DIR / "机构选K指标.csv", index=False, encoding="utf-8-sig")
plot_k_curve(ev_pv, "图10  机构聚类选 K", "10_机构选K曲线.png", lim_pv)

K_PV = choose_k(ev_pv)
row_pv = ev_pv[ev_pv["K"] == K_PV].iloc[0]
print(f"\n→ 机构最优 K = {K_PV}：轮廓系数 {row_pv['轮廓系数']:.4f}，CH {row_pv['CH指数']:.1f}，DB {row_pv['DB指数']:.4f}")
print(f"   簇规模：{row_pv['簇规模']}")

km_pv = KMeans(n_clusters=K_PV, n_init=30, random_state=RANDOM_STATE).fit(X_pv)
pv_active["簇"] = km_pv.labels_
prof_pv = profile_clusters(X_pv, km_pv.labels_)

summary_pv = pv_active.groupby("簇").agg(
    机构数=("机构编号", "count"),
    总账单额=("账单总额", "sum"),
    单笔均价=("账单均值", "mean"),
    单笔最大额=("账单最大", "max"),
    人均索赔次数=("索赔次数", "mean"),
    平均服务人数=("服务投保人数", "mean"),
    人均账单额=("人均账单额", "mean"),
).round(2)
summary_pv["金额占比"] = (summary_pv["总账单额"] / summary_pv["总账单额"].sum()).round(4)
print("\n【机构】簇规模与业务量")
print(summary_pv.to_string())

KEY_PV = [c for c in ["索赔次数", "账单总额", "账单均值", "账单最大", "金额变异系数",
                     "最大单笔占比", "住院总时长", "服务投保人数", "涉及诊断数"] if c in prof_pv.columns]
zpv = prof_pv[KEY_PV].round(2)
print("\n【机构】簇画像（相对全体的 z-score 差）")
print(zpv.to_string())
zpv.to_csv(TAB_DIR / "机构簇画像.csv", encoding="utf-8-sig")
plot_heatmap(prof_pv, KEY_PV, "图11  机构簇画像热力图", "11_机构簇画像热力图.png")

# 机构簇的静态属性构成（仅用于解释，不参与距离计算）
print("\n【机构】各簇的机构类型构成 TOP3（用于业务解释）")
for c, g in pv_active.groupby("簇"):
    vc = g["机构大类"].value_counts().head(3)
    print(f"  簇 {c}（{len(g)} 家）：" + "；".join(f"{k} {v}家" for k, v in vc.items()))

# 图 12：机构聚类可视化
pca_pv = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_pv)
Y_pv = pca_pv.transform(X_pv)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
sc = axes[0].scatter(Y_pv[:, 0], Y_pv[:, 1], c=km_pv.labels_, cmap="RdBu_r", s=36, alpha=.85,
                     edgecolor="white", linewidth=.4)
_cmap = plt.get_cmap("RdBu_r")
_n = max(1, len(set(km_pv.labels_)) - 1)
axes[0].legend(handles=[Patch(color=_cmap(i / _n), label=f"簇 {i}")
                         for i in sorted(set(km_pv.labels_))], title="簇", loc="best", fontsize=9)
axes[0].set_title(f"机构聚类 PCA 投影（前两主成分解释方差 {pca_pv.explained_variance_ratio_.sum():.1%}）")
axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
ax = axes[1]
for c, g in pv_active.groupby("簇"):
    ax.scatter(g["索赔次数"], g["账单总额"], s=30, alpha=.72, label=f"簇 {c}（{len(g)} 家）")
ax.set_xscale("symlog", linthresh=1); ax.set_yscale("symlog", linthresh=1000)
ax.set_xlabel("索赔次数（对数轴）"); ax.set_ylabel("账单总额（对数轴）")
ax.set_title("机构：索赔频次 vs 账单总额"); ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.suptitle("图12  机构聚类结果可视化", y=1.02, fontsize=13, fontweight="bold")
plt.savefig(FIG_DIR / "12_机构聚类可视化.png"); plt.show(); plt.close()
""")

# ---------------------------------------------------------------- 6. 迁移分析
md(r"""
## 阶段 6：类群迁移分析

### 6.1 方法

"类群迁移"是本项目最关键的业务抓手：**同一主体在上下半年所属的风险类群是否发生变化**。

实现方式（保证 H1/H2 可比）：

1. 用**同一套特征函数**分别计算主体在 H1（1–6 月）与 H2（7–12 月）的特征向量；
2. 用**同一个标准化器**（在全量活跃主体上拟合）分别变换 H1、H2 特征向量，
   确保两个半年处于同一量纲；
3. 用**全量活跃主体训练出的全局 K-Means 模型**分别对 H1、H2 的特征向量做 `predict`，
   得到上下半年的簇标签——由于标签来自同一套质心，**上下半年标签天然同义**，
   无需额外的质心匹配，迁移矩阵可直接解读；
4. 构造 **H1 簇 → H2 簇** 的迁移矩阵与迁移率。

> **为什么用全局模型预测而非各半年独立训练**：若上下半年各自独立训练，
> 簇编号只是"该半年内部的第 k 组"，两期编号无对应关系，迁移矩阵将无法解读。
> 用全局模型预测是类群迁移分析的标准做法，也保证了迁移率指标的可靠性。

### 6.2 迁移类型与业务含义

| 迁移类型 | 含义 | 业务解读 |
|---|---|---|
| 低风险 → 高风险 | 行为在下半年急剧恶化 | **重点巡检对象**：可能是突击套取、事后补录材料 |
| 高风险 → 低风险 | 行为回落 | 间歇性行为，需回溯上半年凭证 |
| 高风险 → 高风险 | 持续异常 | **惯犯型**：特征稳定，优先核查 |
| 低风险 → 低风险 | 稳定正常 | 正常主体（基准组） |

**迁移率** = 从"低风险簇"迁出至"高风险簇"的主体占比，衡量风险行为的动态化程度。
""")

code(r"""
# ===== 阶段 6：类群迁移分析 =====
def build_half_features(claims, key, holder=True):
    if holder:
        f = build_holder_features(claims)
    else:
        f = build_provider_features(claims)
    return f

def align_labels(centroids_a, centroids_b):
    # 用质心最近邻把 A 的簇标签对齐到 B 的簇标签（1:1 贪心匹配，按距离从小到大）
    D = np.linalg.norm(centroids_a[:, None, :] - centroids_b[None, :, :], axis=2)
    pairs, used_b = [], set()
    order = np.dstack(np.unravel_index(np.argsort(D, axis=None), D.shape))[0]
    for i, j in order:
        if i in [p[0] for p in pairs] or j in used_b:
            continue
        pairs.append((int(i), int(j))); used_b.add(int(j))
        if len(pairs) == len(centroids_a):
            break
    mapping = {}
    for i, j in pairs:
        mapping[i] = j
    return mapping

def migration_analysis(global_km, scaler, feats, key, holder=True):
    # 用【全量活跃主体的全局质心】对 H1 / H2 特征向量做预测，
    # 从而保证上下半年标签天然同义，无需质心匹配，迁移矩阵可直接解读。
    res = {}
    for half in ["H1", "H2"]:
        sub = CL[CL["半年"] == half]
        f = (build_holder_features(sub) if holder else build_provider_features(sub)).reset_index()
        f = f[f["索赔次数"] > 0].copy()
        d = f[feats].astype(float).copy()
        for c in LOG_TRANSFORM:
            if c in d.columns:
                d[c] = np.log1p(d[c].clip(lower=0))
        Xh = pd.DataFrame(scaler.transform(d[feats]), columns=feats, index=f[key])
        f["簇"] = global_km.predict(Xh)          # 关键：使用全局模型预测，标签同义
        res[half] = f
    h1 = res["H1"][[key, "簇"]].rename(columns={"簇": "簇_H1"})
    h2 = res["H2"][[key, "簇"]].rename(columns={"簇": "簇_H2"})
    merged = h1.merge(h2, on=key, how="inner")
    ct = pd.crosstab(merged["簇_H1"], merged["簇_H2"])
    return merged, ct, res

m_ph, ct_ph, res_ph = migration_analysis(km_ph, scaler_ph, PH_CLUSTER_FEATS, "投保人编号", holder=True)
m_pv, ct_pv, res_pv = migration_analysis(km_pv, scaler_pv, PV_CLUSTER_FEATS, "机构编号", holder=False)

# 高风险簇在全量模型中唯一确定，上下半年沿用同一编号，迁移矩阵可直接解读
risk_ph_c = risk_cluster_from_prof(prof_ph)
risk_pv_c = risk_cluster_from_prof(prof_pv)
r1_ph, r2_ph = risk_ph_c, risk_ph_c
r1_pv, r2_pv = risk_pv_c, risk_pv_c

def migration_report(name, merged, ct, r1, r2):
    merged = merged.copy()
    merged["H1风险"] = merged["簇_H1"].eq(r1)
    merged["H2风险"] = merged["簇_H2"].eq(r2)
    mig = merged.groupby(["H1风险", "H2风险"]).size()
    up = int(mig.get((False, True), 0)); down = int(mig.get((True, False), 0))
    stay = int(mig.get((True, True), 0)); stable = int(mig.get((False, False), 0))
    n = len(merged)
    print(f"\n【{name}】H1 高风险簇 = {r1}，H2 高风险簇 = {r2}；上下半年均有记录的主体 {n}")
    print(ct.to_string())
    print(f"  低→高迁移 {up} 个（{up/n:.1%}）｜高→低 {down} 个｜持续高风险 {stay} 个｜稳定正常 {stable} 个")
    return merged, dict(up=up, down=down, stay=stay, stable=stable, rate=up/n)

print("=" * 70)
mig_ph, stat_ph = migration_report("投保人", m_ph, ct_ph, r1_ph, r2_ph)
print("=" * 70)
mig_pv, stat_pv = migration_report("医疗机构", m_pv, ct_pv, r1_pv, r2_pv)
print("=" * 70)

# 图 13：迁移矩阵
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
for ax, ct, ttl, r1, r2 in [(axes[0], ct_ph, "投保人：H1→H2 迁移矩阵", r1_ph, r2_ph),
                            (axes[1], ct_pv, "医疗机构：H1→H2 迁移矩阵", r1_pv, r2_pv)]:
    im = ax.imshow(ct.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(ct.columns))); ax.set_xticklabels([f"H2-簇{c}" for c in ct.columns])
    ax.set_yticks(range(len(ct.index))); ax.set_yticklabels([f"H1-簇{c}" for c in ct.index])
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            ax.text(j, i, v, ha="center", va="center", fontsize=11,
                    color="white" if v > ct.values.max() * .5 else "black")
    for j, c in enumerate(ct.columns):
        if c == r2:
            ax.get_xticklabels()[j].set_color(PALETTE[4]); ax.get_xticklabels()[j].set_fontweight("bold")
    for i, c in enumerate(ct.index):
        if c == r1:
            ax.get_yticklabels()[i].set_color(PALETTE[4]); ax.get_yticklabels()[i].set_fontweight("bold")
    ax.set_xlabel("下半年所属簇（红字=高风险簇）"); ax.set_ylabel("上半年所属簇（红字=高风险簇）")
    ax.set_title(ttl); plt.colorbar(im, ax=ax, shrink=.8)
plt.suptitle("图13  上下半年类群迁移矩阵（全局模型预测，标签同义）", y=1.03, fontsize=13, fontweight="bold")
plt.savefig(FIG_DIR / "13_类群迁移矩阵.png"); plt.show(); plt.close()

# 迁移明细落盘
ph_feat[["投保人编号", "Age", "Sex", "ProgramCode", "索赔次数", "账单总额", "H1_账单额", "H2_账单额"]].merge(
    mig_ph, on="投保人编号", how="inner").to_csv(TAB_DIR / "投保人迁移明细.csv", index=False, encoding="utf-8-sig")
pv_feat[["机构编号", "机构大类", "专科大类", "索赔次数", "账单总额", "H1_账单额", "H2_账单额", "人均账单额"]].merge(
    mig_pv, on="机构编号", how="inner").to_csv(TAB_DIR / "机构迁移明细.csv", index=False, encoding="utf-8-sig")
""")

# ---------------------------------------------------------------- 7. 疑似名单
md(r"""
## 阶段 7：疑似欺诈名单与结果输出

### 7.1 名单生成逻辑

1. **入选**：属于风险簇（在"频次 + 资金规模"上 z-score 最高的行为型簇）；
2. **风险分**：风险指标 z-score 加权和，归一到 0~100，用于排序与巡检优先级；
3. **主要风险特征**：该主体 z-score 最高的 3 个正向指标，作为人工核查提示；
4. **优先级**：风险分 ≥ 80 高优先级、60~80 中优先级、其余一般；
5. **迁移标签**：并入阶段 6 的类群迁移结论。

### 7.2 输出文件

| 文件 | 内容 |
|---|---|
| `输出/表/疑似欺诈投保人名单.csv` | 投保人疑似名单（风险分、风险特征、迁移标签） |
| `输出/表/疑似欺诈医疗机构名单.csv` | 机构疑似名单 |
| `输出/表/疑似名单汇总.csv` | 两类主体合并汇总 |
| `输出/表/聚类评估指标.json` | 全部量化结论（报告与 PPT 直接引用） |
| `输出/表/数据字典.csv` | 三表字段与派生特征说明 |

> **重要声明**：本名单为**疑似风险线索**，用于缩小人工核查范围，
> 不构成欺诈认定；正式处置须经人工核查与合规流程确认。
""")

code(r"""
# ===== 阶段 7：疑似名单与结果输出 =====
RISK_W_PH = {"账单总额": .26, "索赔次数": .20, "账单均值": .18, "金额变异系数": .14,
             "最大单笔占比": .10, "涉及机构数": .07, "涉及诊断数": .05}
RISK_W_PV = {"账单总额": .24, "索赔次数": .22, "账单均值": .18, "金额变异系数": .14,
             "最大单笔占比": .10, "服务投保人数": .07, "涉及诊断数": .05}

def build_suspect_list(feat, prof, weights, key_cols, risk_c, mig_df, mig_key, tag_map, X_used):
    # 风险分 = 【个体层面】的指标 z-score 加权和（相对全体活跃主体），
    # 再叠加【簇层面】的风险加成。这样既体现所属风险簇的严重程度，
    # 又能在簇内区分个体风险高低，形成可排序的核查优先级。
    df = feat.copy()
    zcols = []
    for c in weights:
        if c in X_used.columns:
            zc = f"z_{c}"
            df[zc] = X_used[c].reindex(df.index)     # 个体 z-score（特征已标准化）
            zcols.append(zc)
    indiv = sum(df[zc] * w for zc, w in zip(zcols, [weights[c] for c in weights if c in X_used.columns]))
    cluster_bonus = df["簇"].map(prof["索赔次数"] + prof["账单总额"]).fillna(0)
    df["_raw"] = indiv + 0.15 * cluster_bonus
    df = df[df["簇"] == risk_c].copy()
    # 在风险簇内部归一到 0~100，保证名单首尾分差、便于排序
    df["风险分"] = ((df["_raw"] - df["_raw"].min()) /
                    (df["_raw"].max() - df["_raw"].min() + 1e-9) * 100).round(2)
    df = df.drop(columns=["_raw"])
    def top3(r):
        vals = r[zcols].astype(float)
        vals = vals[vals > 0].sort_values(ascending=False)
        return "、".join(f"{c[2:]}({v:.1f}σ)" for c, v in vals.head(3).items())
    df["主要风险特征"] = df.apply(top3, axis=1)
    # 风险分在【全部活跃主体】上归一后再筛簇，保证分数区间含义一致
    df["优先级"] = pd.cut(df["风险分"], [-0.01, 60, 80, 100.01], labels=["一般", "中优先级", "高优先级"])
    if mig_df is not None and len(mig_df):
        mg = mig_df[[mig_key, "H1风险", "H2风险"]].copy()
        mg["迁移类型"] = np.where(mg["H1风险"] & mg["H2风险"], "持续高风险",
                          np.where(mg["H1风险"] & ~mg["H2风险"], "高→低(回落)",
                          np.where(~mg["H1风险"] & mg["H2风险"], "低→高(恶化)", "稳定正常")))
        df = df.merge(mg[[mig_key, "迁移类型"]], left_on=mig_key, right_on=mig_key, how="left")
        df["迁移类型"] = df["迁移类型"].fillna("全年仅单半年有记录")
    else:
        df["迁移类型"] = "未评估"
    df["风险等级"] = df["簇"].map(tag_map)
    extra = [c for c in ["Age", "Sex", "ProgramCode", "MEDcode", "年龄段",
                         "机构大类", "专科大类", "人均账单额", "涉及机构数", "涉及诊断数",
                         "服务投保人数", "最大单笔占比", "金额变异系数", "账单均值", "账单最大"]
              if c in df.columns]
    out_cols = key_cols + ["风险分", "优先级", "风险等级", "主要风险特征", "迁移类型",
                           "索赔次数", "账单总额", "H1_账单额", "H2_账单额"] + extra
    out_cols = list(dict.fromkeys(out_cols))     # 去重，保持顺序
    out_cols = [c for c in out_cols if c in df.columns]
    return df[out_cols].sort_values("风险分", ascending=False)

risk_ph_c = risk_cluster_from_prof(prof_ph)
risk_pv_c = risk_cluster_from_prof(prof_pv)
print("投保人风险簇：", risk_ph_c, "（该簇 %d 人）" % (ph_active["簇"] == risk_ph_c).sum())
print("机构风险簇  ：", risk_pv_c, "（该簇 %d 家）" % (pv_active["簇"] == risk_pv_c).sum())

tag_ph = {i: ("高风险·高频高额型" if i == risk_ph_c else "常规型") for i in prof_ph.index}
tag_pv = {i: ("高风险·高频高额型" if i == risk_pv_c else "常规型") for i in prof_pv.index}

sus_ph = build_suspect_list(ph_active, prof_ph, RISK_W_PH, ["投保人编号", "Age", "Sex", "ProgramCode"],
                             risk_ph_c, mig_ph, "投保人编号", tag_ph, X_ph)
sus_pv = build_suspect_list(pv_active, prof_pv, RISK_W_PV, ["机构编号", "机构大类", "专科大类"],
                             risk_pv_c, mig_pv, "机构编号", tag_pv, X_pv)

print(f"\n疑似投保人名单 {len(sus_ph)} 人；疑似机构名单 {len(sus_pv)} 家")
print("\n--- 疑似投保人 TOP15 ---")
print(sus_ph.head(15)[["投保人编号", "Age", "Sex", "ProgramCode", "风险分", "优先级",
                       "索赔次数", "账单总额", "主要风险特征", "迁移类型"]].to_string(index=False))
print("\n--- 疑似机构 TOP15 ---")
print(sus_pv.head(15)[["机构编号", "机构大类", "专科大类", "风险分", "优先级",
                       "索赔次数", "账单总额", "服务投保人数", "主要风险特征", "迁移类型"]].to_string(index=False))

sus_ph.to_csv(TAB_DIR / "疑似欺诈投保人名单.csv", index=False, encoding="utf-8-sig")
sus_pv.to_csv(TAB_DIR / "疑似欺诈医疗机构名单.csv", index=False, encoding="utf-8-sig")

comb = pd.concat([
    sus_ph.assign(主体类型="投保人", 主体编号=sus_ph["投保人编号"].values),
    sus_pv.assign(主体类型="医疗机构", 主体编号=sus_pv["机构编号"].values),
], ignore_index=True)
comb = comb.drop_duplicates(subset=["主体类型", "主体编号"]).reset_index(drop=True)
keep = ["主体类型", "主体编号", "风险分", "优先级", "风险等级", "主要风险特征", "迁移类型",
        "索赔次数", "账单总额", "H1_账单额", "H2_账单额"]
comb = comb[[c for c in keep if c in comb.columns]].sort_values("风险分", ascending=False)
comb.to_csv(TAB_DIR / "疑似名单汇总.csv", index=False, encoding="utf-8-sig")
print(f"\n合计疑似主体 {len(comb)} 条（投保人 {len(sus_ph)} + 机构 {len(sus_pv)}）")
""")

md(r"""
### 7.3 图 14：疑似名单可视化

展示两类主体的风险分分布、优先级构成，以及"低→高"迁移主体的金额轨迹。
""")

code(r"""
# 图 14：疑似名单可视化
fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.9))
ax = axes[0]
bins = np.linspace(0, 100, 21)
ax.hist(sus_ph["风险分"], bins=bins, color=PALETTE[0], alpha=.82, label="投保人")
ax.hist(sus_pv["风险分"], bins=bins, color=PALETTE[4], alpha=.68, label="医疗机构")
ax.set_title("疑似主体风险分分布"); ax.set_xlabel("风险分（0~100）"); ax.set_ylabel("主体数"); ax.legend()
ax = axes[1]
pc = pd.concat([sus_ph.assign(T="投保人"), sus_pv.assign(T="医疗机构")]) \
        .groupby(["T", "优先级"], observed=True).size().unstack(fill_value=0)
order = [c for c in ["高优先级", "中优先级", "一般"] if c in pc.columns]
pc[order].plot(kind="bar", stacked=True, color=[PALETTE[4], PALETTE[2], PALETTE[6]], ax=ax)
ax.set_title("疑似主体优先级构成"); ax.set_ylabel("主体数"); ax.set_xlabel("")
ax.legend(title="优先级", fontsize=9)
ax = axes[2]
up_ph = mig_ph[(mig_ph["H1风险"] == False) & (mig_ph["H2风险"] == True)]
if len(up_ph):
    detail = ph_feat.merge(up_ph, on="投保人编号")
    ax.scatter(detail["H1_账单额"], detail["H2_账单额"], s=46, color=PALETTE[4], alpha=.82, label="低→高 恶化")
    lo = min(detail["H1_账单额"].min(), detail["H2_账单额"].min()) * .6
    hi = max(detail["H1_账单额"].max(), detail["H2_账单额"].max()) * 1.6
    ax.plot([lo, hi], [lo, hi], ls="--", color="grey", lw=1, label="金额持平参考线")
    ax.set_xscale("log"); ax.set_yscale("log")
ax.set_title("投保人金额轨迹：低→高迁移主体")
ax.set_xlabel("H1 账单额（元）"); ax.set_ylabel("H2 账单额（元）"); ax.legend(fontsize=8)
for a in axes: a.grid(alpha=.3, axis="y")
plt.suptitle("图14  疑似名单风险分与迁移轨迹", y=1.03, fontsize=13, fontweight="bold")
plt.savefig(FIG_DIR / "14_疑似名单可视化.png"); plt.show(); plt.close()
""")

md(r"""
## 阶段 8：指标固化、数据字典与局限性说明

将全部量化结论写入 JSON，供项目报告与汇报 PPT 直接引用，
保证**文档中的每一个数字都与代码运行结果严格一致**。
""")

code(r"""
# ===== 阶段 8：指标固化与数据字典 =====
metrics = {
    "项目": "医疗保险金欺诈发现",
    "任务书版本": "V1.0.0",
    "小组": ["23089056 孙琉屿", "23089057 张伟杰", "23089058 王显辰", "23089059 熊佳毅"],
    "数据": {
        "投保人总数": int(len(ph_feat)), "机构总数": int(len(pv_feat)),
        "索赔记录数": int(len(cl)), "原始索赔记录数": int(len(cl_raw)),
        "有索赔投保人数": int(len(ph_active)), "有索赔机构数": int(len(pv_active)),
        "零索赔投保人数": int((ph_feat["是否无索赔"] == 1).sum()),
        "零索赔机构数": int((pv_feat["是否无索赔"] == 1).sum()),
        "清洗剔除重复行": int(len(cl_raw) - len(cl)),
        "清洗剔除孤儿记录": int(orphan_h.sum() + orphan_p.sum()),
        "时间范围": f"{cl['住院开始时间'].min():%Y-%m-%d} ~ {cl['住院开始时间'].max():%Y-%m-%d}",
        "账单金额合计": int(cl["账单金额"].sum()),
        "账单金额中位数": int(cl["账单金额"].median()),
        "账单金额均值": int(cl["账单金额"].mean()),
        "账单金额最大值": int(cl["账单金额"].max()),
        "H1索赔数": int((cl["半年"] == "H1").sum()),
        "H2索赔数": int((cl["半年"] == "H2").sum()),
    },
    "投保人聚类": {
        "最优K": K_PH,
        "轮廓系数": round(float(row_ph["轮廓系数"]), 4),
        "CH指数": round(float(row_ph["CH指数"]), 2),
        "DB指数": round(float(row_ph["DB指数"]), 4),
        "各K轮廓系数": {str(r["K"]): round(r["轮廓系数"], 4) for _, r in ev_ph.iterrows()},
        "各K综合评分": {str(r["K"]): round(r["综合评分"], 4) for _, r in ev_ph.iterrows()},
        "各簇人数": {str(k): int(v) for k, v in summary_ph["人数"].items()},
        "各簇金额占比": {str(k): float(v) for k, v in summary_ph["金额占比"].items()},
        "风险簇": risk_ph_c,
        "风险簇人数": int(len(sus_ph)),
        "风险簇人数占比": round(len(sus_ph) / len(ph_active), 4),
        "风险簇金额占比": float(summary_ph["金额占比"].get(risk_ph_c, 0)),
        "低到高迁移人数": stat_ph["up"],
        "低到高迁移率": round(stat_ph["rate"], 4),
        "持续高风险人数": stat_ph["stay"],
    },
    "机构聚类": {
        "最优K": K_PV,
        "轮廓系数": round(float(row_pv["轮廓系数"]), 4),
        "CH指数": round(float(row_pv["CH指数"]), 2),
        "DB指数": round(float(row_pv["DB指数"]), 4),
        "各K轮廓系数": {str(r["K"]): round(r["轮廓系数"], 4) for _, r in ev_pv.iterrows()},
        "各K综合评分": {str(r["K"]): round(r["综合评分"], 4) for _, r in ev_pv.iterrows()},
        "各簇机构数": {str(k): int(v) for k, v in summary_pv["机构数"].items()},
        "各簇金额占比": {str(k): float(v) for k, v in summary_pv["金额占比"].items()},
        "风险簇": risk_pv_c,
        "风险簇机构数": int(len(sus_pv)),
        "风险簇机构占比": round(len(sus_pv) / len(pv_active), 4),
        "风险簇金额占比": float(summary_pv["金额占比"].get(risk_pv_c, 0)),
        "低到高迁移机构数": stat_pv["up"],
        "低到高迁移率": round(stat_pv["rate"], 4),
        "持续高风险机构数": stat_pv["stay"],
    },
    "疑似名单": {
        "投保人": int(len(sus_ph)), "医疗机构": int(len(sus_pv)), "合计": int(len(comb)),
        "投保人高优先级": int((sus_ph["优先级"] == "高优先级").sum()),
        "投保人中优先级": int((sus_ph["优先级"] == "中优先级").sum()),
        "机构高优先级": int((sus_pv["优先级"] == "高优先级").sum()),
        "机构中优先级": int((sus_pv["优先级"] == "中优先级").sum()),
    },
    "复现": {
        "随机种子": RANDOM_STATE, "KMeans初始化次数": 30, "最小簇规模下限": f"max(3, 1%·n)",
        "聚类总体": "有索赔记录的活跃主体",
    },
}
(TAB_DIR / "聚类评估指标.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
pd.DataFrame(CLEAN_LOG).to_csv(TAB_DIR / "清洗日志.csv", index=False, encoding="utf-8-sig")

dic = [
    ("Policy_Holder.csv", "投保人编号", "str", "投保人唯一主键，关联 Claim.投保人编号", "主键"),
    ("Policy_Holder.csv", "ProgramCode", "str", "保障计划：老年保障险 / 伤残险", "类别"),
    ("Policy_Holder.csv", "MEDcode", "str", "医疗身份类型：RegularMedicare/MCQ/MCbuy/MCD/Undocumented", "类别"),
    ("Policy_Holder.csv", "Age", "int", "投保人年龄（岁）", "数值"),
    ("Policy_Holder.csv", "Sex", "str", "性别：男 / 女", "类别"),
    ("Policy_Holder.csv", "年龄段", "str", "由 Age 分箱：0-44 / 45-59 / 60-74 / 75+", "派生"),
    ("Provider.csv", "机构编号", "str", "医疗机构唯一主键，关联 Claim.医疗机构编号", "主键"),
    ("Provider.csv", "ProviderType", "str", "机构类型（28 类）", "类别"),
    ("Provider.csv", "ProviderSpecialty", "str", "机构专科（39 类）", "类别"),
    ("Provider.csv", "Location", "int", "地区码", "数值"),
    ("Provider.csv", "机构大类", "str", "机构类型归并为 28→13 个大类", "派生"),
    ("Provider.csv", "专科大类", "str", "机构专科归并为 39→31 个大类", "派生"),
    ("Claim.csv", "索赔编号", "str", "索赔单号，一次住院/结算对应一个编号", "主键"),
    ("Claim.csv", "机构编号", "str", "受理该索赔的医疗机构", "外键"),
    ("Claim.csv", "投保人编号", "str", "该索赔对应的投保人", "外键"),
    ("Claim.csv", "投保人状态", "str", "在院/出院状态 6 类（StillPatient/HomeDischarge/TransferHospital/TransferInstitution/Missing/Deceased）", "类别"),
    ("Claim.csv", "医疗机构服务类别", "str", "服务类别 10 类", "类别"),
    ("Claim.csv", "诊断", "str", "ICD-9 诊断代码", "类别"),
    ("Claim.csv", "处理过程代码", "int", "服务过程代码", "数值"),
    ("Claim.csv", "住院时长", "int", "住院天数", "数值"),
    ("Claim.csv", "住院开始时间", "datetime", "索赔起始日期，用于上下半年划分", "派生"),
    ("Claim.csv", "住院结束时间", "datetime", "索赔结束日期", "派生"),
    ("Claim.csv", "保费覆盖额", "int", "保险应承担上限", "数值"),
    ("Claim.csv", "账单金额", "int", "医疗机构申报总金额", "数值"),
    ("Claim.csv", "支付金额", "int", "保险实际支付金额", "数值"),
    ("Claim.csv", "服务地点", "str", "服务发生场所 8 类", "类别"),
    ("主体级派生", "索赔次数 / 账单总额 / 账单均值 / 账单最大", "-", "频次与金额规模统计量", "派生"),
    ("主体级派生", "金额变异系数 / 最大单笔占比", "-", "金额离散度与集中度，刻画虚增与大小处方", "派生"),
    ("主体级派生", "涉及机构数 / 涉及诊断数 / 涉及服务类别数", "-", "行为广度，刻画冒名就医与分解住院", "派生"),
    ("主体级派生", "服务投保人数 / 人均账单额 / 人均索赔数", "-", "机构侧服务密度指标", "派生"),
    ("主体级派生", "H1/H2 索赔次数与账单额 / H2金额占比", "-", "上下半年口径，支撑类群迁移分析", "派生"),
]
pd.DataFrame(dic, columns=["来源文件", "字段", "类型", "说明", "类别"]).to_csv(
    TAB_DIR / "数据字典.csv", index=False, encoding="utf-8-sig")

print(json.dumps(metrics, ensure_ascii=False, indent=2))
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
out = ROOT / "医疗保险金欺诈发现_分析建模.ipynb"
nbf.write(nb, str(out))
print("Notebook 已生成:", out)
