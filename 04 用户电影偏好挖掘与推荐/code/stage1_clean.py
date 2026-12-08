# -*- coding: utf-8 -*-
"""
Stage 1 | 数据理解与清洗
------------------------------------------------------------------
输入：数据/ 下 7 张原始表
输出：
  输出/数据源/clean_media.csv        清洗后收视明细（用户-物品-时长）
  输出/表格/01_清洗规则影响.csv      每条清洗规则的影响量
  输出/表格/02_数据概览.csv          各表规模概览
  输出/表格/03_时长分布.csv          观看时长分布
  输出/图表/01_*.png                 EDA 图表
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CLEAN, FIG_DIR, SRC_DIR, TAB_DIR, raw_path, save_fig, setup_style)

import matplotlib.pyplot as plt
import seaborn as sns

setup_style()

LOG: list[str] = []


def log(msg: str) -> None:
    print(msg)
    LOG.append(msg)


# ----------------------------------------------------------------------------
# 0. 原始表概览
# ----------------------------------------------------------------------------
def load_raw() -> dict:
    """读取 7 张原始表，统一列名（原表列名带 t_<hash>_<id> 前缀，去掉便于使用）。"""
    log("=" * 78)
    log("Stage 1  数据理解与清洗")
    log("=" * 78)

    raw = {}
    # 收视明细为 GBK 编码，其余为 UTF-8(BOM)
    raw["media"] = pd.read_csv(
        raw_path("media"), encoding="gbk",
        usecols=["phone_no", "duration", "station_name", "origin_time", "end_time",
                 "owner_code", "owner_name", "category_name", "res_type",
                 "vod_title", "program_title"],
    )
    for key in ("userevents", "bill", "pay", "order"):
        df = pd.read_csv(raw_path(key), encoding="utf-8-sig")
        df.columns = [c.split(".")[-1] for c in df.columns]
        raw[key] = df
    raw["tv"] = pd.read_csv(raw_path("tv"), encoding="utf-8-sig")
    raw["livelabel"] = pd.read_csv(raw_path("livelabel"), encoding="utf-8-sig")

    log("\n【原始表概览】")
    overview = []
    for k, df in raw.items():
        overview.append({
            "表名": k,
            "行数": len(df),
            "列数": df.shape[1],
            "用户数": df["phone_no"].nunique() if "phone_no" in df.columns else "-",
        })
        log(f"  {k:<12} 行数={len(df):>9,}  列数={df.shape[1]:>2}  "
            f"用户数={df['phone_no'].nunique() if 'phone_no' in df.columns else '-'}")
    pd.DataFrame(overview).to_csv(os.path.join(TAB_DIR, "02_数据概览.csv"),
                                  index=False, encoding="utf-8-sig")
    return raw


# ----------------------------------------------------------------------------
# 1. 收视明细清洗
# ----------------------------------------------------------------------------
def clean_media(raw: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    log("\n【收视明细 media_index1 清洗】")
    df = raw["media"].copy()
    n0 = len(df)
    steps = []

    def record(rule: str, desc: str, before: int, after: int, detail: str = "") -> None:
        steps.append({"规则": rule, "说明": desc, "清洗前记录数": before,
                      "清洗后记录数": after, "剔除记录数": before - after, "备注": detail})
        log(f"  [{rule}] {desc}: {before:,} -> {after:,}  (剔除 {before - after:,}) {detail}")

    # --- 1.1 时长单位校验：duration(毫秒) vs (end_time - origin_time)(秒) ---
    df["session_sec"] = (pd.to_datetime(df["end_time"]) -
                         pd.to_datetime(df["origin_time"])).dt.total_seconds()
    df["watch_sec"] = df["duration"] / 1000.0
    # 原始物品名：res_type=1 → 点播节目(vod_title)；res_type=0 → 直播节目(program_title)
    df["item_raw"] = np.where(df["res_type"] == 1, df["vod_title"], df["program_title"])
    df["item_raw"] = df["item_raw"].astype(str).str.strip()
    agree = (df["watch_sec"] - df["session_sec"]).abs().le(5).mean()
    log(f"  单位校验: duration/1000 与 (end_time-origin_time) 一致率 = {agree:.4%}  "
        f"→ duration 单位确认为毫秒")
    record("单位校验", "duration 由毫秒换算为秒，与会话时长交叉验证", n0, n0,
           f"一致率{agree:.2%}")

    # --- 1.2 时间字段规范化 ---
    for c in ("origin_time", "end_time"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df = df.dropna(subset=["origin_time", "end_time", "phone_no"])
    record("时间规范化", "解析 origin_time/end_time，丢弃时间无法解析或关键字段缺失的记录",
           n0, len(df))

    # 点播（res_type=1）记录无 station_name（互动电视点播无固定频道），
    # 统一归入虚拟频道，保证后续按键去重与频道画像可正常运行。
    df["station_norm"] = df["station_name"].fillna("互动电视点播")

    # --- 1.3 剔除无效时长与切台噪声 ---
    before = len(df)
    df = df[df["watch_sec"] > 0]
    record("无效时长", "剔除 duration <= 0 的空记录", before, len(df))
    before = len(df)
    df = df[df["watch_sec"] >= CLEAN["DUR_MIN_SEC"]]
    record("切台噪声", f"剔除单次观看 < {CLEAN['DUR_MIN_SEC']} 秒的切台/误操作记录",
           before, len(df))

    # --- 1.4 剔除待机无效记录 ---
    before = len(df)
    df = df[df["session_sec"] <= CLEAN["STANDBY_SEC"]]
    df = df[(df["session_sec"] - df["watch_sec"]) <= CLEAN["STANDBY_GAP_SEC"]]
    record("待机剔除",
           f"剔除会话跨度 > {CLEAN['STANDBY_SEC']//3600} 小时，"
           f"或跨度远大于实际观看时长（差值 > {CLEAN['STANDBY_GAP_SEC']} 秒）的待机未关断记录",
           before, len(df))

    # --- 1.5 剔除重复收视（先归并 EPG 冗余，再按主键去重） ---
    # 同一 (频道, 起止时间) 时段在 EPG 中可能挂多个节目条目，且重复行 duration 完全相同，
    # 说明是同一次收视事件被重复落库。此处取全库出现频次最高的节目作为该时段的主节目
    # （已验证：对同一时段，跨用户的主节目 100% 一致），再按主键去重。
    before = len(df)
    grp = CLEAN["DEDUP_GROUP"]
    cnt = (df.groupby(grp + ["item_raw"], dropna=False)
             .size().reset_index(name="_n")
             .sort_values(grp + ["_n"], ascending=[True] * len(grp) + [False]))
    canon = cnt.groupby(grp, dropna=False).head(1).set_index(grp)["item_raw"]
    idx = pd.MultiIndex.from_frame(df[grp]) if len(grp) > 1 else df[grp[0]]
    df["item"] = df["item_raw"].values
    df["item"] = pd.Series(canon.reindex(idx).values, index=df.index)
    df["epg_merged"] = df["item"].ne(df["item_raw"])
    log(f"  EPG 冗余归并：{(df['epg_merged']).sum():,} 行映射到全库主节目标题")
    df = df.drop_duplicates(subset=CLEAN["DEDUP_KEY"], keep="first")
    record("重复收视", "按 (用户, 频道, 起止时间, 资源类型) 去重，保留首次记录", before, len(df))

    # --- 1.6 剔除特殊线路（纯广播音频线路） ---
    before = len(df)
    kw = CLEAN["SPECIAL_LINE_KEYWORDS"]
    df = df[~df["station_norm"].astype(str).apply(
        lambda s: any(k in s for k in kw))]
    record("特殊线路", f"剔除纯音频广播线路（关键字：{'、'.join(kw)}）", before, len(df))

    # --- 1.7 剔除政企用户 ---
    before = len(df)
    ent_grades = CLEAN["ENTERPRISE_GRADES"]
    ent_codes = CLEAN["ENTERPRISE_OWNER_CODES"]
    is_ent = df["owner_name"].isin(ent_grades)
    is_ent |= df["owner_code"].isin(ent_codes)
    df = df[~is_ent]
    record("政企用户", f"剔除等级为 {'/'.join(ent_grades)} 或 owner_code 属于 {ent_codes} 的政企用户记录",
           before, len(df))

    # --- 1.8 剔除无订购记录的用户（孤儿收视记录） ---
    before = len(df)
    valid_users = set(raw["order"]["phone_no"].unique())
    df = df[df["phone_no"].isin(valid_users)]
    record("孤儿记录", "剔除在订购表中无档案的用户的收视记录", before, len(df))

    # --- 1.9 构造物品（item）列 ---
    # item 已在 EPG 归并步骤确定（主节目），此处仅补充类型标识
    df["item_type"] = np.where(df["res_type"] == 1, "点播", "直播")
    df = df[df["item"].notna() & df["item"].astype(str).str.strip().ne("")]

    # --- 1.10 物品名称规范化（去除末尾集号，利于聚合） ---
    df["item_clean"] = (df["item"].astype(str)
                        .str.replace(r"\(\d+\)$", "", regex=True)
                        .str.replace(r"[（(]\d+[)）]$", "", regex=True)
                        .str.strip())

    df = df.sort_values("origin_time").reset_index(drop=True)
    log(f"\n  清洗后：记录数 {n0:,} -> {len(df):,} "
        f"({len(df)/n0:.2%})，用户 {df['phone_no'].nunique():,}，"
        f"物品 {df['item_clean'].nunique():,}")

    steps_df = pd.DataFrame(steps)
    steps_df.to_csv(os.path.join(TAB_DIR, "01_清洗规则影响.csv"), index=False,
                    encoding="utf-8-sig")
    return df, steps_df


# ----------------------------------------------------------------------------
# 2. 其他业务表清洗
# ----------------------------------------------------------------------------
def clean_business(raw: dict) -> dict:
    log("\n【业务表清洗】")
    out = {}

    # 订单表
    o = raw["order"].copy()
    n0 = len(o)
    o = o.drop_duplicates()
    log(f"  order_index: 去重 {n0:,} -> {len(o):,}")
    o = o[~o["offername"].astype(str).apply(
        lambda s: any(k in s for k in CLEAN["SPECIAL_OFFER_KEYWORDS"]))]
    o = o[~o["owner_name"].isin(CLEAN["ENTERPRISE_GRADES"])]
    o = o[~o["owner_code"].isin(CLEAN["ENTERPRISE_OWNER_CODES"])]
    log(f"  order_index: 剔除特殊专线产品与政企用户 -> {len(o):,}，"
        f"用户 {o['phone_no'].nunique():,}")
    out["order"] = o

    # 用户状态事件表
    ue = raw["userevents"].copy()
    ue = ue.drop_duplicates()
    ue = ue[~ue["owner_name"].isin(CLEAN["ENTERPRISE_GRADES"])]
    ue = ue[ue["run_name"].isin(["正常", "欠费暂停", "主动暂停", "创建"])]
    out["userevents"] = ue
    log(f"  mediamatch_userevents: 清洗后 {len(ue):,}，用户 {ue['phone_no'].nunique():,}")

    # 账单表
    b = raw["bill"].copy()
    b = b.drop_duplicates()
    b = b[~b["owner_name"].isin(CLEAN["ENTERPRISE_GRADES"])]
    b = b[b["should_pay"] >= 0]          # 剔除负数冲销/退费
    b["year_month"] = pd.to_datetime(b["year_month"], errors="coerce")
    b = b.dropna(subset=["year_month"])
    out["bill"] = b
    log(f"  mmconsume_billevents: 清洗后 {len(b):,}，用户 {b['phone_no'].nunique():,}")

    # 支付表
    p = raw["pay"].copy()
    p = p.drop_duplicates()
    p = p[~p["owner_name"].isin(CLEAN["ENTERPRISE_GRADES"])]
    p["event_time"] = pd.to_datetime(p["event_time"], errors="coerce")
    p = p.dropna(subset=["event_time"])
    out["pay"] = p
    log(f"  mmconsume_payevents: 清洗后 {len(p):,}，用户 {p['phone_no'].nunique():,}")
    return out


# ----------------------------------------------------------------------------
# 3. EDA 图表
# ----------------------------------------------------------------------------
def make_eda_figs(media: pd.DataFrame, biz: dict) -> None:
    log("\n【生成 EDA 图表】")

    # 图1：清洗漏斗（按规则展示剔除量，突出各规则的实际影响）
    steps = pd.read_csv(os.path.join(TAB_DIR, "01_清洗规则影响.csv"))
    steps = steps[steps["剔除记录数"] > 0].sort_values("剔除记录数", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 5.6))
    n0 = steps["清洗前记录数"].iloc[0]
    colors = ["#257de0" if v < n0 * 0.05 else "#f47230" for v in steps["剔除记录数"]]
    ax.barh(steps["规则"], steps["剔除记录数"], color=colors, height=0.62)
    ax.set_xlabel("该规则剔除的记录数")
    ax.set_title("数据清洗：各规则剔除量")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    for y, (v, r) in enumerate(zip(steps["剔除记录数"], steps["清洗后记录数"])):
        ax.text(v + steps["剔除记录数"].max() * 0.015, y,
                f"{v:,}  ({v/n0:.2%})  →  剩余 {r:,}", va="center", fontsize=9)
    ax.set_xlim(0, steps["剔除记录数"].max() * 1.38)
    save_fig(fig, "01_数据清洗漏斗.png")

    # 图1b：清洗前后规模对比
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    vals = [n0, int(steps["清洗后记录数"].iloc[-1])]
    ax.bar(["清洗前", "清洗后"], vals, color=["#c2c2c2", "#257de0"], width=0.5)
    ax.set_ylabel("收视记录数")
    ax.set_title(f"清洗前后数据量对比（保留 {vals[1]/n0:.1%}）")
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.01, f"{v:,}", ha="center", fontsize=11)
    ax.set_ylim(0, max(vals) * 1.08)
    save_fig(fig, "01b_清洗前后对比.png")

    # 图2：观看时长分布
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    w = media["watch_sec"] / 60.0
    axes[0].hist(np.clip(w, 0, 240), bins=60, color="#257de0", edgecolor="white", linewidth=0.4)
    axes[0].set_xlabel("单次观看时长（分钟，截断至 240）")
    axes[0].set_ylabel("记录数")
    axes[0].set_title("单次观看时长分布")
    axes[0].yaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    axes[0].grid(axis="x", visible=False)

    q = media["watch_sec"].quantile([.25, .5, .75, .9, .99]).values / 60
    axes[1].barh([f"P{int(p*100)}" for p in (.25, .5, .75, .9, .99)], q,
                 color=["#9dc8f7", "#6aabf1", "#338ced", "#1757ac", "#0e3d7e"], height=0.6)
    axes[1].set_xlabel("观看时长（分钟）")
    axes[1].set_title("观看时长分位数")
    for i, v in enumerate(q):
        axes[1].text(v + q.max() * 0.01, i, f"{v:.1f}", va="center", fontsize=9)
    axes[1].grid(axis="y", visible=False)
    save_fig(fig, "02_观看时长分布.png")

    # 图3：频道贡献 Top20
    fig, ax = plt.subplots(figsize=(11, 6.2))
    g = media.groupby("station_norm").agg(记录数=("watch_sec", "size"),
                                           总时长分钟=("watch_sec", lambda s: s.sum() / 60))
    g = g.sort_values("总时长分钟", ascending=False).head(20).sort_values("总时长分钟")
    ax.barh(g.index, g["总时长分钟"], color="#257de0", height=0.68)
    ax.set_xlabel("累计观看时长（分钟）")
    ax.set_title("频道观看时长贡献 Top 20")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    save_fig(fig, "03_频道贡献Top20.png")

    # 图4：收视时段热力（星期 x 小时）
    fig, ax = plt.subplots(figsize=(11, 4.8))
    m2 = media.copy()
    m2["星期"] = m2["origin_time"].dt.dayofweek
    m2["小时"] = m2["origin_time"].dt.hour
    piv = m2.pivot_table(index="星期", columns="小时", values="watch_sec",
                         aggfunc="sum", fill_value=0)
    piv = piv / 60.0
    sns.heatmap(piv, cmap=sns.light_palette("#257de0", as_cmap=True), ax=ax,
                cbar_kws={"label": "观看时长（分钟）"}, linewidths=0.2, linecolor="white")
    ax.set_xlabel("小时"); ax.set_ylabel("星期（0=周一）")
    ax.set_title("一周收视时段热力图")
    ax.grid(False)
    save_fig(fig, "04_收视时段热力图.png")

    # 图5：用户活跃分层与消费
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    per_user = media.groupby("phone_no")["watch_sec"].sum() / 60
    bins = [0, 60, 180, 600, 1500, 100000]
    names = ["<1小时", "1-3小时", "3-10小时", "10-25小时", ">25小时"]
    cnt = pd.cut(per_user, bins=bins, labels=names).value_counts().reindex(names)
    axes[0].bar(names, cnt.values, color="#257de0", width=0.6)
    axes[0].set_ylabel("用户数"); axes[0].set_title("用户月累计观看时长分层")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="x", visible=False)
    for i, v in enumerate(cnt.values):
        axes[0].text(i, v + cnt.max() * 0.02, f"{v:,}", ha="center", fontsize=9)

    bill = biz["bill"]
    bill["ym"] = bill["year_month"].dt.to_period("M")
    recent = bill[bill["ym"] >= bill["ym"].max() - 11]
    spend = recent.groupby("phone_no")["should_pay"].sum()
    sbins = [0, 10, 30, 60, 100000]
    snames = ["0-10元", "10-30元", "30-60元", ">60元"]
    scnt = pd.cut(spend, bins=sbins, labels=snames).value_counts().reindex(snames).fillna(0)
    axes[1].bar(snames, scnt.values, color="#f47230", width=0.6)
    axes[1].set_ylabel("用户数"); axes[1].set_title("用户近 12 个月消费分层")
    axes[1].grid(axis="x", visible=False)
    for i, v in enumerate(scnt.values):
        axes[1].text(i, v + max(scnt.max(), 1) * 0.02, f"{int(v):,}", ha="center", fontsize=9)
    save_fig(fig, "05_用户活跃与消费分层.png")

    # 图6：物品长尾
    fig, ax = plt.subplots(figsize=(11, 4.6))
    cnt_item = media.groupby("item_clean")["phone_no"].nunique().sort_values(ascending=False)
    x = np.arange(len(cnt_item))
    ax.plot(x, cnt_item.values, color="#257de0", linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("物品按被观看用户数降序排名（对数横轴）")
    ax.set_ylabel("观看用户数（对数）")
    ax.set_title("物品长尾分布：观看用户数随排名的衰减")
    ax.annotate(f"前 1% 物品覆盖 {100*cnt_item.head(max(1,len(cnt_item)//100)).sum()/cnt_item.sum():.1f}% 观看量",
                xy=(len(cnt_item) * 0.42, cnt_item.iloc[min(len(cnt_item)//3, len(cnt_item)-1)]),
                fontsize=10, color="#191919")
    ax.grid(True, which="both", linewidth=0.6)
    save_fig(fig, "06_物品长尾分布.png")

    # 表格：时长分布
    media["时长分位"] = pd.cut(media["watch_sec"] / 60,
                              bins=[-0.01, 1, 5, 15, 30, 60, 120, 240, 10**9],
                              labels=["<1分钟", "1-5分钟", "5-15分钟", "15-30分钟",
                                      "30-60分钟", "1-2小时", "2-4小时", ">4小时"])
    dist = media["时长分位"].value_counts().sort_index().reset_index()
    dist.columns = ["时长区间", "记录数"]
    dist["占比"] = dist["记录数"] / len(media)
    dist.to_csv(os.path.join(TAB_DIR, "03_时长分布.csv"), index=False, encoding="utf-8-sig")
    log("  图表与表格已生成")


def main() -> None:
    raw = load_raw()
    media, _ = clean_media(raw)
    biz = clean_business(raw)
    make_eda_figs(media, biz)

    # 输出清洗后的收视明细（后续阶段复用）
    out = media[["phone_no", "owner_name", "station_norm", "origin_time", "end_time",
                 "watch_sec", "session_sec", "res_type", "item_type",
                 "item", "item_clean", "category_name"]].copy()
    out.to_csv(os.path.join(SRC_DIR, "clean_media.csv"), index=False, encoding="utf-8-sig")
    log(f"\n  已输出 {os.path.join(SRC_DIR, 'clean_media.csv')}  ({len(out):,} 行)")

    # 业务表也落盘，供后续阶段使用
    biz["order"].to_csv(os.path.join(SRC_DIR, "clean_order.csv"), index=False, encoding="utf-8-sig")
    biz["bill"].to_csv(os.path.join(SRC_DIR, "clean_bill.csv"), index=False, encoding="utf-8-sig")
    biz["pay"].to_csv(os.path.join(SRC_DIR, "clean_pay.csv"), index=False, encoding="utf-8-sig")
    biz["userevents"].to_csv(os.path.join(SRC_DIR, "clean_userevents.csv"),
                             index=False, encoding="utf-8-sig")

    with open(os.path.join(TAB_DIR, "01_清洗日志.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    log("\n[Stage 1 完成]")


if __name__ == "__main__":
    main()
