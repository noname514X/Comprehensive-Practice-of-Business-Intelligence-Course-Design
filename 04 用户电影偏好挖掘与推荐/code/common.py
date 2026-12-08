# -*- coding: utf-8 -*-
"""
项目：基于机器学习的用户电影偏好挖掘与推荐研究
公共配置：路径、清洗规则参数、推荐算法参数、绘图样式。

所有阶段脚本（stage1~stage4）共用本模块，保证参数集中可复现。
"""
from __future__ import annotations

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 1. 路径
# ----------------------------------------------------------------------------
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 项目根目录
DATA_DIR = os.path.join(BASE, "数据")
OUT_DIR = os.path.join(BASE, "输出")
FIG_DIR = os.path.join(OUT_DIR, "图表")
TAB_DIR = os.path.join(OUT_DIR, "表格")
SRC_DIR = os.path.join(OUT_DIR, "数据源")
NB_DIR = os.path.join(BASE, "分析建模")
DOC_DIR = os.path.join(BASE, "文档")

for _d in (OUT_DIR, FIG_DIR, TAB_DIR, SRC_DIR, NB_DIR, DOC_DIR):
    os.makedirs(_d, exist_ok=True)

RAW_FILES = {
    "media": "media_index1.csv",              # 收视明细（GBK）
    "userevents": "mediamatch_userevents.csv",  # 用户状态事件
    "bill": "mmconsume_billevents.csv",       # 账单事件
    "pay": "mmconsume_payevents.csv",         # 支付事件
    "order": "order_index.csv",               # 订购
    "tv": "table_TV.csv",                     # 节目-类型字典
    "livelabel": "table_livelabel.csv",       # 直播栏目标签字典
}


def raw_path(key: str) -> str:
    return os.path.join(DATA_DIR, RAW_FILES[key])


# ----------------------------------------------------------------------------
# 2. 数据清洗规则（任务书 2.2-1：过滤特殊线路与政企用户，处理待机无效与重复收视）
# ----------------------------------------------------------------------------
CLEAN = {
    # duration 原始单位为毫秒，与 (end_time - origin_time) 一致性校验通过率 99.99%
    "DUR_UNIT_MS": True,
    "DUR_MIN_SEC": 10,          # 小于 10 秒视为切台噪声/误操作，剔除
    "STANDBY_SEC": 14400,       # 单次会话跨度上限（秒），超过视为待机未关断
    "STANDBY_GAP_SEC": 3600,    # 会话跨度 - 观看时长 的最大容许差（秒）
    "ZERO_DUR_DROP": True,      # duration <= 0 剔除
    # 重复收视：主键 (用户, 频道, 开始时间, 结束时间, 资源类型)
    # 注意：同一 (频道, 起止时间) 时段在 EPG 中可能对应多个节目条目（EPG 关联冗余），
    #       且这些重复行的 duration 完全相同，属于同一次收视事件的重复落库，
    #       因此先按 (频道, 起止时间) 归并到全库唯一的主节目标题，再按主键去重。
    "DEDUP_KEY": ["phone_no", "station_norm", "origin_time", "end_time", "res_type"],
    "DEDUP_GROUP": ["station_norm", "origin_time", "end_time"],
    # 特殊线路：纯音频广播线路（无视频内容，不参与内容偏好）
    "SPECIAL_LINE_KEYWORDS": ["广播", "之声", "电台", "飞扬", "交通广播", "金曲广播"],
    # 政企用户：等级为 EE级/HB级，或 owner_code 属于内部/政企专用编码
    "ENTERPRISE_GRADES": ["EE级", "HB级"],
    "ENTERPRISE_OWNER_CODES": [1.0, 5.0, 9.0],
    # 订购表内部专线产品
    "SPECIAL_OFFER_KEYWORDS": ["内部", "专线", "分公司直播频道"],
}

# ----------------------------------------------------------------------------
# 3. 标签体系阈值（MECE 客户标签分层）
# ----------------------------------------------------------------------------
TAGS = {
    # 观看强度分层：按"日均观看分钟"划分
    # 阈值依据本数据集分位数校准：P33≈442, P50≈556, P67≈730
    "ACTIVE_DAILY_MIN": {"重度": 800, "中度": 550, "轻度": 350},
    # 消费分层（元/月）：P50≈26.8, P75≈49.5
    "SPEND_TIER": {"高": 50, "中": 27, "低": 0},
    # 兴趣集中度：Top1 标签占该用户标签强度比例（P50≈0.31, P80≈0.42）
    "CONCENTRATION_HIGH": 0.38,
    "CONCENTRATION_MID": 0.28,
    # 题材广度：覆盖题材数（P20≈19, P80≈23）
    "BREADTH_HIGH": 23,
    "BREADTH_MID": 15,
}

# ----------------------------------------------------------------------------
# 4. 推荐算法参数（任务书 6.4：明确过滤规则、相似度和 Top-N 参数）
# ----------------------------------------------------------------------------
REC = {
    "TOP_N": 10,               # 最终推荐条数
    "CANDIDATE_N": 100,        # 候选召回条数
    "SIM_TOPK": 200,           # 物品相似度保留的近邻数
    "TIME_CUTOFF": "2018-05-26",  # 时间切分：此前为训练集，此后为测试集
    "MIN_ITEM_USERS": 3,       # 物品最少被观看用户数（低于此值视为长尾剔除）
    "MIN_USER_ITEMS": 5,       # 用户最少有效观看物品数（低于此值视为低活）
    "POPULARITY_WINDOW_DAYS": 30,
    # IUF（Inverse User Frequency）惩罚指数：
    # 相似度计算时对高流行度物品降权，抑制推荐结果向全局热门集中。
    # 经离线调参：α=0 时准确率最高但推荐过度集中（唯一物品仅 200 个）；
    # α=0.2 在准确率基本持平的前提下将唯一推荐物品提升至 564 个。
    "IUF_ALPHA": 0.2,
}

# ----------------------------------------------------------------------------
# 5. 绘图样式（遵循数据可视化规范：分类色固定顺序、细线条、弱化网格）
# ----------------------------------------------------------------------------
PALETTE = {
    "s1": "#257de0",  # blue
    "s2": "#f47230",  # orange
    "s3": "#00b894",  # aqua
    "s4": "#f2a600",  # yellow
    "s5": "#ee7fac",  # magenta
    "s6": "#008a17",  # green
    "s7": "#6a4ce2",  # violet
    "s8": "#ec4647",  # red
}
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#1757ac", "#0e3d7e"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

CJK_FONT = "Songti SC"


def setup_style() -> None:
    """统一 matplotlib 中文与视觉样式。"""
    plt.rcParams.update({
        "font.sans-serif": [CJK_FONT, "Arial Unicode MS", "Hiragino Sans GB", "STHeiti"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def save_fig(fig, name: str) -> str:
    """保存图表到 输出/图表/ 并返回路径。"""
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    return path
