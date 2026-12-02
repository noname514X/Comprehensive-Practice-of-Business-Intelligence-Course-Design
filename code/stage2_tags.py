# -*- coding: utf-8 -*-
"""
Stage 2 | 标签库设计与计算
------------------------------------------------------------------
产品标签采用"两个来源 + 三级 MECE 结构"：

  来源 A（点播类，res_type=1）：依据广电播控分类 category_name
        一级 内容形态：电影 / 电视剧 / 综艺 / 教育科普 / 体育 / 广告营销
        二级 题材：动作片、科幻片、国产剧、港台剧 ...
  来源 B（直播类，res_type=0）：依据 table_livelabel.csv 节目单
        一级 内容形态：电影 / 剧场 / 综艺 / 新闻 / 纪实 / 生活 / 教育 / 体育 / 财经 / 军事
        二级 栏目内容三级：戏剧、法制、动画 ...
        附加 适用人群、语言

  三级 属性（两个来源统一）：热度等级、时长档、年代

客户标签采用"四维 MECE 结构"：
  一、基本特征  二、业务特征  三、兴趣爱好  四、分层标签

输出：
  输出/表格/10_客户标签字典.csv
  输出/表格/11_产品标签字典.csv
  输出/表格/12_用户标签结果.csv
  输出/表格/13_物品标签结果.csv
  输出/图表/07_*.png ~ 10_*.png
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PALETTE, SRC_DIR, TAB_DIR, TAGS, raw_path, save_fig, setup_style

import matplotlib.pyplot as plt
import seaborn as sns

setup_style()
LOG: list[str] = []


def log(m: str) -> None:
    print(m)
    LOG.append(m)


# ----------------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------------
def safe_mode(s: pd.Series):
    """安全取众数：全为空或只有一个值时返回该值/None。"""
    s = s.dropna()
    s = s[s.astype(str).str.strip() != ""]
    if len(s) == 0:
        return None
    return s.mode().iloc[0]


def norm_station(s: str) -> str:
    """频道名归一化：去除 '-高清'、'(付费)' 等后缀，便于与节目单关联。"""
    import re
    s = re.sub(r"[-－]?高清|\(付费\)|（付费）", "", str(s))
    return re.sub(r"\s+", "", s)


WEEKDAY = {"星期一": 0, "星期二": 1, "星期三": 2, "星期四": 3,
           "星期五": 4, "星期六": 5, "星期日": 6}


# ----------------------------------------------------------------------------
# 1. 标签体系映射表
# ----------------------------------------------------------------------------
# 一级内容形态归并（点播播控分类 → 标准内容形态）
SHAPE_FROM_CATEGORY = {
    "电视剧场": "电视剧", "家庭影院": "电影", "综艺娱乐": "综艺",
    "科学教育": "教育科普", "教学教育": "教育科普", "广告": "广告营销",
    "娱乐": "综艺", "体育竞技": "体育",
}
# 二级题材归并（播控分类的细分类型 → 标准题材）
SUBGENRE_FROM_CATEGORY = {
    # 电影
    "动作": "动作片", "科幻": "科幻片", "科学": "科幻片", "爱情": "爱情片",
    "喜剧": "喜剧片", "悬念": "悬疑片", "恐怖": "恐怖片", "历史": "历史片",
    "战争": "战争片", "动画片": "动画片", "其他": "其他电影",
    # 电视剧
    "大陆剧场": "国产剧", "港台剧场": "港台剧", "日韩剧场": "日韩剧",
    "欧美剧场": "欧美剧", "其他": "其他剧",
}
# 直播节目单 一级类型 → 标准内容形态
SHAPE_FROM_LIVELABEL = {
    "电影": "电影", "剧场": "电视剧", "综艺": "综艺", "新闻": "新闻",
    "纪实": "纪录片", "生活": "生活服务", "教育": "教育科普",
    "体育": "体育", "财经": "财经", "军事": "军事纪录片",
}

# ----------------------------------------------------------------------------
# 频道级兜底标签体系
# ----------------------------------------------------------------------------
# table_livelabel.csv 仅覆盖 50 个频道，而收视数据涉及 129 个直播频道，
# 约 45% 的观看时长落在节目单未覆盖的频道上。为保证标签覆盖率，
# 依据频道名称的语义特征建立"频道 → 一级内容形态"的兜底映射规则，
# 规则在节目单命中时优先级更高（节目单为准，兜底规则补齐）。
CHANNEL_FALLBACK_RULES = [
    # (正则关键字, 标准内容形态, 二级题材)
    (r"电影|影院|珠江电影|CHC", "电影", "其他电影"),
    (r"剧场|影视|5I经典", "电视剧", "其他剧"),
    (r"体育|竞赛|高尔夫|垂钓|乒羽|围棋|篮球|赛车|极速|先锋", "体育", "体育赛事"),
    (r"新闻|报道|资讯|经科|经济|财经", "新闻", "新闻资讯"),
    (r"少儿|卡通|动画|宝贝家|优漫|卡酷|金鹰|嘉佳", "教育科普", "动画片"),
    (r"纪录|纪实|探索|国际台|环球", "纪录片", "纪录片"),
    (r"音乐|金曲|声|戏曲|精品欣赏", "生活服务", "文艺音乐"),
    (r"购物|快乐购物|家家|优购物|南方购物|央广购物", "生活服务", "电视购物"),
    (r"气象|生活|美食|旅游|健康|家庭|理财|房产|茶", "生活服务", "生活服务"),
    (r"教育|教学|现代教育|CETV|英语辅导|国防军事", "教育科普", "教育"),
    (r"综艺|娱乐|廣|凤凰中文|明珠台|翡翠台", "综艺", "综艺"),
    (r"卫视|公共", "电视剧", "其他剧"),
]


def channel_fallback_shape(station: str) -> tuple[str, str]:
    """依据频道名称规则返回 (一级内容形态, 二级题材) 兜底标签。"""
    s = str(station)
    for pat, shape, genre in CHANNEL_FALLBACK_RULES:
        if re.search(pat, s):
            return shape, genre
    return "其他", "其他"


# ----------------------------------------------------------------------------
# 2. 构建节目单（channel × 星期 × 时段 → 标签）
# ----------------------------------------------------------------------------
def build_epg_label() -> pd.DataFrame:
    """读取 table_livelabel.csv，构造直播商品的标签来源表。"""
    lv = pd.read_csv(raw_path("livelabel"), encoding="utf-8-sig")
    lv["栏目类型"] = lv["栏目类型"].fillna("未分类")
    lv["栏目内容.三级."] = lv["栏目内容.三级."].fillna("未分类")
    lv["适用人群"] = lv["适用人群"].fillna("未分类")
    lv["语言"] = lv["语言"].fillna("未分类")
    lv["ch"] = lv["频道"].map(norm_station)
    lv["wd"] = lv["星期"].map(WEEKDAY)

    def to_min(s):
        p = str(s).split(":")
        return int(p[0]) * 60 + int(p[1])

    lv["sh"] = lv["开始时间"].map(to_min)
    lv["eh"] = lv["结束时间"].map(to_min)
    # 跨零点的时段（如 23:00-01:00）拆分为两段
    lv["eh"] = lv["eh"].where(lv["eh"] > lv["sh"], 24 * 60)
    log(f"  节目单加载：{len(lv):,} 条栏目 × {lv['ch'].nunique()} 个频道")
    return lv


def build_bucket_label_table(media: pd.DataFrame, lv: pd.DataFrame) -> pd.DataFrame:
    """
    构建直播商品的时段标签查表：(归一化频道, 星期, 5分钟桶) → 标签。
    先把收视记录聚合到桶粒度（规模小、可精确匹配节目单时段），
    匹配节目单时段区间得到标签；同一桶命中多条节目单时取观看量最大的那条。
    """
    live = media[media["item_type"] == "直播"].copy()
    live["ch"] = live["station_norm"].map(norm_station)
    live["wd"] = live["origin_time"].dt.dayofweek
    live["bucket"] = (live["origin_time"].dt.hour * 60 +
                      live["origin_time"].dt.minute // 5 * 5)

    agg = (live.groupby(["ch", "wd", "bucket"], as_index=False)
           .agg(记录数=("watch_sec", "size"), 观看秒=("watch_sec", "sum")))

    merged = agg.merge(lv[["ch", "wd", "sh", "eh", "栏目类型", "栏目内容.三级.",
                           "适用人群", "语言"]],
                       on=["ch", "wd"], how="inner")
    matched = merged[(merged["bucket"] >= merged["sh"]) &
                     (merged["bucket"] < merged["eh"])].copy()
    matched = matched.sort_values("观看秒", ascending=False)
    matched = matched.drop_duplicates(subset=["ch", "wd", "bucket"], keep="first")

    table = matched[["ch", "wd", "bucket", "栏目类型", "栏目内容.三级.",
                     "适用人群", "语言"]].rename(columns={
        "栏目类型": "直播一级类型", "栏目内容.三级.": "直播二级类型"})
    total = agg["观看秒"].sum()
    hit = agg.merge(table[["ch", "wd", "bucket"]], on=["ch", "wd", "bucket"], how="left")
    cov = hit["直播一级类型"].notna() if "直播一级类型" in hit else None
    log(f"  直播产品标签关联：桶级命中 {table.shape[0]:,}/{agg.shape[0]:,}，"
        f"覆盖观看时长 {agg.merge(table[['ch','wd','bucket','直播一级类型']], on=['ch','wd','bucket'], how='left').loc[lambda d: d['直播一级类型'].notna(),'观看秒'].sum()/total:.2%}")
    return table


# ----------------------------------------------------------------------------
# 3. 产品标签库
# ----------------------------------------------------------------------------
def build_product_tags() -> tuple[pd.DataFrame, pd.DataFrame]:
    log("=" * 78)
    log("Stage 2  标签库设计与计算")
    log("=" * 78)
    media = pd.read_csv(os.path.join(SRC_DIR, "clean_media.csv"),
                        parse_dates=["origin_time", "end_time"])
    log(f"  读入清洗后收视明细：{len(media):,} 行，用户 {media['phone_no'].nunique():,}，"
        f"物品 {media['item_clean'].nunique():,}")

    # ---- 3.1 直播记录打标签（桶级查表 + many-to-one 回贴） ----
    lv = build_epg_label()
    bucket_labels = build_bucket_label_table(media, lv)
    media["ch"] = media["station_norm"].map(norm_station)
    media["wd"] = media["origin_time"].dt.dayofweek
    media["bucket"] = (media["origin_time"].dt.hour * 60 +
                       media["origin_time"].dt.minute // 5 * 5)
    media = media.merge(bucket_labels, on=["ch", "wd", "bucket"], how="left")

    # ---- 3.2 点播记录：依据播控分类打标签 ----
    is_vod = media["item_type"] == "点播"
    media["播控一级"] = np.where(
        is_vod,
        media["category_name"].astype(str).str.replace("/", "\\").str.split("\\").str[0]
        .map(SHAPE_FROM_CATEGORY),
        np.nan)
    media["播控二级"] = np.where(
        is_vod,
        media["category_name"].astype(str).str.replace("/", "\\").str.split("\\").str[1]
        .fillna("").replace("nan", ""),
        np.nan)

    # ---- 3.3 统一的一级内容形态 / 二级题材 ----
    # 优先级：点播播控分类 > 直播节目单 > 频道兜底规则
    shape = media["播控一级"].copy()
    shape = shape.fillna(media["直播一级类型"].map(SHAPE_FROM_LIVELABEL))
    # 兜底：按频道名规则补齐节目单未覆盖的频道
    fb = media["station_norm"].map(channel_fallback_shape)
    fb_shape = fb.map(lambda t: t[0])
    fb_genre = fb.map(lambda t: t[1])
    need_fb = shape.isna() & (media["item_type"] == "直播")
    shape = shape.fillna(fb_shape.where(need_fb))
    media["内容形态"] = shape.fillna("其他")
    media["兜底标签"] = need_fb & media["内容形态"].notna()

    genre = pd.Series(pd.NA, index=media.index, dtype=object)
    vod = is_vod & media["内容形态"].eq("电影")
    genre.loc[vod] = media.loc[vod, "播控二级"].map(SUBGENRE_FROM_CATEGORY)
    vod_tv = is_vod & media["内容形态"].eq("电视剧")
    genre.loc[vod_tv] = media.loc[vod_tv, "播控二级"].map(SUBGENRE_FROM_CATEGORY)
    # 直播：用节目单二级类型；若节目单未细分类，则退回一级类型
    live_m = media["直播二级类型"].notna()
    live_genre = media["直播二级类型"].copy()
    unclassified = live_genre.isna() | live_genre.eq("未分类")
    live_genre.loc[unclassified] = media.loc[unclassified, "直播一级类型"]
    genre.loc[live_m] = live_genre[live_m]
    # 直播兜底：频道级题材
    genre.loc[media["兜底标签"]] = fb_genre[media["兜底标签"]]
    media["题材"] = genre.fillna("其他")
    log(f"  标签来源：点播播控 {is_vod.sum():,} 行、直播节目单 "
        f"{live_m.sum():,} 行、频道兜底 {media['兜底标签'].sum():,} 行")
    log(f"  内容形态未覆盖记录：{(media['内容形态']=='其他').sum():,} "
        f"({(media['内容形态']=='其他').mean():.2%})")

    # ---- 3.4 聚合到物品级 ----
    item_agg = (media.groupby("item_clean")
                .agg(观看次数=("watch_sec", "size"),
                     总时长秒=("watch_sec", "sum"),
                     观看用户数=("phone_no", "nunique"),
                     内容形态=("内容形态", safe_mode),
                     题材=("题材", safe_mode),
                     适用人群=("适用人群", safe_mode),
                     语言=("语言", safe_mode),
                     代表频道=("station_norm", safe_mode),
                     首次观看=("origin_time", "min"),
                     最后观看=("origin_time", "max"))
                .reset_index().rename(columns={"item_clean": "物品名称"}))
    item_agg["内容形态"] = item_agg["内容形态"].fillna("其他")
    item_agg["题材"] = item_agg["题材"].fillna("其他")
    item_agg["适用人群"] = item_agg["适用人群"].fillna("未分类")
    item_agg["语言"] = item_agg["语言"].fillna("未分类")
    log(f"  产品标签库：{len(item_agg):,} 个物品，"
        f"内容形态 {item_agg['内容形态'].nunique()} 类，题材 {item_agg['题材'].nunique()} 类")

    # ---- 3.5 三级属性 ----
    item_agg["年代"] = item_agg["首次观看"].dt.year.astype(str) + "年"
    item_agg["时长档"] = pd.cut(
        item_agg["总时长秒"] / item_agg["观看次数"] / 60,
        bins=[-0.01, 30, 60, 120, 10 ** 9],
        labels=["短篇(<30分钟)", "中篇(30-60分钟)", "长篇(60-120分钟)", "超长(>120分钟)"]
    ).astype(str)
    item_agg["热度等级"] = pd.cut(
        item_agg["观看用户数"], bins=[0, 1, 2, 10, 50, 10 ** 9],
        labels=["长尾", "冷门", "一般", "热门", "爆款"]).astype(str)

    item_agg["平均观看分钟"] = (item_agg["总时长秒"] / item_agg["观看次数"] / 60).round(2)
    item_agg["总时长分钟"] = (item_agg["总时长秒"] / 60).round(1)

    item_tags = item_agg[["物品名称", "内容形态", "题材", "适用人群", "语言", "年代",
                          "时长档", "热度等级", "观看次数", "观看用户数",
                          "总时长分钟", "平均观看分钟", "代表频道",
                          "首次观看", "最后观看"]].copy()
    item_tags.to_csv(os.path.join(TAB_DIR, "13_物品标签结果.csv"), index=False,
                      encoding="utf-8-sig")

    # ---- 3.6 产品标签字典 ----
    rows = []
    for shape_ in sorted(item_tags["内容形态"].unique()):
        sub = item_tags[item_tags["内容形态"] == shape_]
        rows.append({"标签层级": "一级·内容形态", "一级内容形态": shape_, "二级题材": "-",
                     "物品数": len(sub), "观看用户数": int(sub["观看用户数"].sum()),
                     "总时长分钟": round(sub["总时长分钟"].sum(), 1),
                     "时长占比": round(sub["总时长分钟"].sum() / item_tags["总时长分钟"].sum(), 4)})
        for gen in sorted(sub["题材"].unique()):
            g = sub[sub["题材"] == gen]
            rows.append({"标签层级": "二级·题材", "一级内容形态": shape_, "二级题材": gen,
                         "物品数": len(g), "观看用户数": int(g["观看用户数"].sum()),
                         "总时长分钟": round(g["总时长分钟"].sum(), 1),
                         "时长占比": round(g["总时长分钟"].sum() / item_tags["总时长分钟"].sum(), 4)})
    pd.DataFrame(rows).to_csv(os.path.join(TAB_DIR, "11_产品标签字典.csv"),
                              index=False, encoding="utf-8-sig")
    log("  产品标签字典已输出")
    return item_tags, media


# ----------------------------------------------------------------------------
# 4. 客户标签库
# ----------------------------------------------------------------------------
def build_customer_tags(item_tags: pd.DataFrame, media: pd.DataFrame) -> pd.DataFrame:
    log("\n【客户标签库】")
    order = pd.read_csv(os.path.join(SRC_DIR, "clean_order.csv"))
    bill = pd.read_csv(os.path.join(SRC_DIR, "clean_bill.csv"), parse_dates=["year_month"])
    pay = pd.read_csv(os.path.join(SRC_DIR, "clean_pay.csv"), parse_dates=["event_time"])

    tagmap = item_tags.set_index("物品名称")[["内容形态", "题材"]].to_dict("index")
    media = media.copy()
    media["内容形态"] = media["item_clean"].map(lambda x: tagmap.get(x, {}).get("内容形态", "其他"))
    media["题材"] = media["item_clean"].map(lambda x: tagmap.get(x, {}).get("题材", "其他"))

    order_by = {u: g for u, g in order.groupby("phone_no")}
    bill_by = {u: g for u, g in bill.groupby("phone_no")}
    pay_by = {u: g for u, g in pay.groupby("phone_no")}
    bmax = bill["year_month"].max()
    cutoff = bmax - pd.DateOffset(months=11)

    rows = []
    for uid, g in media.groupby("phone_no"):
        dur_min = g["watch_sec"].sum() / 60
        o = order_by.get(uid)
        b = bill_by.get(uid)
        p = pay_by.get(uid)
        rec = {
            "用户ID": uid,
            # ---- 一、基本特征 ----
            "用户等级": safe_mode(g["owner_name"]),
            "主营模式": safe_mode(g["item_type"]),
            "首次观看日": g["origin_time"].min().date(),
            "最近观看日": g["origin_time"].max().date(),
            # ---- 二、业务特征 ----
            "观看时长分钟": round(dur_min, 1),
            "观看天数": g["origin_time"].dt.date.nunique(),
            "观看次数": len(g),
            "观看物品数": g["item_clean"].nunique(),
            "观看频道数": g["station_norm"].nunique(),
            "覆盖时段数": g["origin_time"].dt.hour.nunique(),
            "晚间占比": round((g["origin_time"].dt.hour >= 19).mean(), 4),
            "周末占比": round((g["origin_time"].dt.dayofweek >= 5).mean(), 4),
            "订购产品数": len(o) if o is not None else 0,
            "订购产品族": int(o["offername"].nunique()) if o is not None else 0,
            "在用产品": int(o[o["business_name"] == "正常状态"]["offername"].nunique())
                       if o is not None else 0,
            "年消费额": round(float(b[b["year_month"] >= cutoff]["should_pay"].sum()), 2)
                       if b is not None else 0.0,
            "月均消费": round(float(b[b["year_month"] >= cutoff]["should_pay"].sum() / 12), 2)
                       if b is not None else 0.0,
            "支付次数": len(p) if p is not None else 0,
            "支付方式数": int(p["payment_name"].nunique()) if p is not None else 0,
            # ---- 三、兴趣爱好 ----
        }
        genre = g.groupby("题材")["watch_sec"].sum().sort_values(ascending=False)
        shape = g.groupby("内容形态")["watch_sec"].sum().sort_values(ascending=False)
        total = genre.sum() if genre.sum() > 0 else 1
        rec.update({
            "首要题材": genre.index[0] if len(genre) else "未知",
            "次要题材": genre.index[1] if len(genre) > 1 else "无",
            "首选内容形态": shape.index[0] if len(shape) else "未知",
            "题材覆盖数": len(genre),
            "兴趣集中度": round(float(genre.iloc[0] / total), 4) if len(genre) else 0.0,
            "Top3题材占比": round(float(genre.head(3).sum() / total), 4) if len(genre) else 0.0,
            "兴趣标签": "|".join(genre.head(3).index) if len(genre) else "未知",
            "主导频道": g.groupby("station_norm")["watch_sec"].sum().idxmax(),
            "主导频道占比": round(float(g.groupby("station_norm")["watch_sec"].sum().max()
                                       / g["watch_sec"].sum()), 4),
        })
        rows.append(rec)

    tags = pd.DataFrame(rows)

    # ---- 四、分层标签（阈值取自 common.TAGS，依据本数据集分位数校准） ----
    tags["日均观看分钟"] = (tags["观看时长分钟"] / tags["观看天数"]).round(1)

    def act_level(v):
        t = TAGS["ACTIVE_DAILY_MIN"]
        return "重度活跃" if v >= t["重度"] else ("中度活跃" if v >= t["中度"] else
                                                 ("轻度活跃" if v >= t["轻度"] else "低活跃"))

    def spend_level(v):
        t = TAGS["SPEND_TIER"]
        return "高消费" if v >= t["高"] else ("中消费" if v >= t["中"] else
                                             ("低消费" if v > 0 else "无消费"))

    def conc_level(v):
        t = TAGS["CONCENTRATION_HIGH"]
        m = TAGS["CONCENTRATION_MID"]
        return "兴趣专一" if v >= t else ("兴趣集中" if v >= m else "兴趣广泛")

    def breadth_level(v):
        t = TAGS["BREADTH_HIGH"]
        m = TAGS["BREADTH_MID"]
        return "题材广博" if v >= t else ("题材中等" if v >= m else "题材单一")

    tags["活跃分层"] = tags["日均观看分钟"].apply(act_level)
    tags["消费分层"] = tags["月均消费"].apply(spend_level)
    tags["兴趣集中度分层"] = tags["兴趣集中度"].apply(conc_level)
    tags["题材广度分层"] = tags["题材覆盖数"].apply(breadth_level)
    # 价值分层：以活跃度与消费额的综合得分分位数为界，保证三档均有区分度
    act_rank = tags["日均观看分钟"].rank(pct=True)
    spend_rank = tags["月均消费"].rank(pct=True)
    tags["价值得分"] = (0.6 * act_rank + 0.4 * spend_rank).round(4)
    tags["用户价值分层"] = pd.cut(
        tags["价值得分"], bins=[-0.01, 0.45, 0.75, 1.01],
        labels=["低价值", "中价值", "高价值"]).astype(str)

    tags.to_csv(os.path.join(TAB_DIR, "12_用户标签结果.csv"), index=False, encoding="utf-8-sig")
    log(f"  客户标签库：{len(tags):,} 个用户 × {tags.shape[1]} 个标签字段")

    # ---- 客户标签字典 ----
    dim = {
        "用户等级": "一·基本特征", "主营模式": "一·基本特征",
        "首次观看日": "一·基本特征", "最近观看日": "一·基本特征",
        "观看时长分钟": "二·业务特征", "观看天数": "二·业务特征",
        "观看次数": "二·业务特征", "观看物品数": "二·业务特征",
        "观看频道数": "二·业务特征", "覆盖时段数": "二·业务特征",
        "晚间占比": "二·业务特征", "周末占比": "二·业务特征",
        "订购产品数": "二·业务特征", "订购产品族": "二·业务特征",
        "在用产品": "二·业务特征", "年消费额": "二·业务特征",
        "月均消费": "二·业务特征", "支付次数": "二·业务特征",
        "支付方式数": "二·业务特征",
        "首要题材": "三·兴趣爱好", "次要题材": "三·兴趣爱好",
        "首选内容形态": "三·兴趣爱好", "题材覆盖数": "三·兴趣爱好",
        "兴趣集中度": "三·兴趣爱好", "Top3题材占比": "三·兴趣爱好",
        "兴趣标签": "三·兴趣爱好", "主导频道": "三·兴趣爱好",
        "主导频道占比": "三·兴趣爱好",
        "活跃分层": "四·分层标签", "消费分层": "四·分层标签",
        "兴趣集中度分层": "四·分层标签", "题材广度分层": "四·分层标签",
        "用户价值分层": "四·分层标签", "日均观看分钟": "二·业务特征", "价值得分": "四·分层标签",
    }
    rows = []
    for col in tags.columns:
        nun = tags[col].nunique()
        vals = ""
        if nun <= 12:
            vals = "、".join(map(str, sorted(tags[col].dropna().unique(), key=str)))
        rows.append({"标签名称": col, "所属维度": dim.get(col, "一·基本特征"),
                     "标签类型": "枚举" if nun <= 12 else "数值",
                     "取值示例": vals, "用户覆盖率": round(float(tags[col].notna().mean()), 4),
                     "不同取值数": nun})
    pd.DataFrame(rows).to_csv(os.path.join(TAB_DIR, "10_客户标签字典.csv"),
                              index=False, encoding="utf-8-sig")
    log(f"  客户标签字典：{len(rows)} 个标签")
    return tags


# ----------------------------------------------------------------------------
# 5. 标签可视化
# ----------------------------------------------------------------------------
def make_tag_figs(tags: pd.DataFrame, item_tags: pd.DataFrame) -> None:
    log("\n【生成标签图表】")

    # 图7：内容形态分布 + 题材 Top
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    g = (item_tags.groupby("内容形态")
         .agg(物品数=("物品名称", "size"), 观看用户数=("观看用户数", "sum"),
              时长分钟=("总时长分钟", "sum"))
         .sort_values("时长分钟", ascending=False))
    g = g[g["时长分钟"] > 0]
    axes[0].barh(g.index[::-1], g["时长分钟"][::-1], color="#257de0", height=0.66)
    axes[0].set_xlabel("累计观看时长（分钟）")
    axes[0].set_title("产品标签：一级内容形态时长分布")
    axes[0].grid(axis="y", visible=False)
    axes[0].xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    for i, v in enumerate(g["时长分钟"][::-1]):
        axes[0].text(v + g["时长分钟"].max() * 0.015, i, f"{v:,.0f}", va="center", fontsize=9)

    h = item_tags["热度等级"].value_counts().reindex(
        ["爆款", "热门", "一般", "冷门", "长尾"]).fillna(0)
    axes[1].bar(h.index, h.values,
                color=["#0e3d7e", "#257de0", "#6aabf1", "#9dc8f7", "#cce3fd"], width=0.62)
    axes[1].set_ylabel("物品数")
    axes[1].set_title("产品标签：热度分级分布")
    axes[1].grid(axis="x", visible=False)
    for i, v in enumerate(h.values):
        axes[1].text(i, v + h.max() * 0.015, f"{int(v):,}", ha="center", fontsize=9)
    save_fig(fig, "07_产品标签分布.png")

    # 图8：客户标签分层（4 个饼图）
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))

    def pie(ax, series, title):
        vc = series.value_counts()
        cols = [PALETTE[f"s{i+1}"] for i in range(len(vc))]
        ax.pie(vc.values, labels=[f"{k}\n{v:,}人" for k, v in vc.items()],
               colors=cols, startangle=90, counterclock=False,
               wedgeprops={"edgecolor": "white", "linewidth": 1.6},
               textprops={"fontsize": 9, "color": "#191919"})
        ax.set_title(title, fontsize=12)

    pie(axes[0, 0], tags["用户价值分层"], "用户价值分层")
    pie(axes[0, 1], tags["活跃分层"], "活跃分层")
    pie(axes[1, 0], tags["消费分层"], "消费分层")
    pie(axes[1, 1], tags["兴趣集中度分层"], "兴趣集中度分层")
    save_fig(fig, "08_客户标签分层.png")

    # 图9：兴趣题材 × 价值分层 矩阵
    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    ct = pd.crosstab(tags["首要题材"], tags["用户价值分层"])
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index[:14]]
    order = [c for c in ["高价值", "中价值", "低价值"] if c in ct.columns]
    ct = ct[order]
    sns.heatmap(ct, cmap=sns.light_palette("#257de0", as_cmap=True), ax=ax,
                annot=True, fmt="d", linewidths=0.6, linecolor="white",
                cbar_kws={"label": "用户数"}, annot_kws={"fontsize": 9})
    ax.set_xlabel("用户价值分层")
    ax.set_ylabel("首要兴趣题材")
    ax.set_title("用户兴趣题材 × 价值分层 分布矩阵")
    ax.grid(False)
    save_fig(fig, "09_兴趣题材价值矩阵.png")

    # 图10：首选内容形态的观看时长分布
    fig, ax = plt.subplots(figsize=(11.4, 4.9))
    present = [m for m in tags["首选内容形态"].value_counts().index[:8]]
    data = [tags.loc[tags["首选内容形态"] == m, "观看时长分钟"].values for m in present]
    bp = ax.boxplot(data, labels=present, patch_artist=True, widths=0.55,
                    medianprops={"color": "#191919", "linewidth": 1.6},
                    flierprops={"marker": "o", "markersize": 3,
                                "markerfacecolor": "#c2c2c2", "markeredgecolor": "none"})
    cols = [PALETTE[f"s{i+1}"] for i in range(len(present))]
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.85)
        patch.set_edgecolor("white"); patch.set_linewidth(1.4)
    ax.set_ylabel("月观看时长（分钟）")
    ax.set_title("不同首选内容形态用户的观看时长分布")
    ax.grid(axis="x", visible=False)
    save_fig(fig, "10_内容形态观看时长.png")


def main() -> None:
    item_tags, media = build_product_tags()
    tags = build_customer_tags(item_tags, media)
    make_tag_figs(tags, item_tags)
    with open(os.path.join(TAB_DIR, "02_标签日志.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    log("\n[Stage 2 完成]")


if __name__ == "__main__":
    main()
