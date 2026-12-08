# -*- coding: utf-8 -*-
"""
Stage 3 | 用户画像构建
------------------------------------------------------------------
以家庭/用户为单位，把 Stage 2 的客户标签与产品标签聚合成可检索、
可分析的用户收视偏好视图。

画像结构：
  · 概览段（基本信息 + 消费 + 活跃）
  · 兴趣段（题材画像 / 形态画像 / 频道画像 / 内容清单）
  · 摘要段（自然语言画像描述 + 推荐候选池）

输出：
  输出/表格/14_用户画像表.csv
  输出/表格/15_画像样例解读.csv
  输出/数据源/user_profile.json      （可直接供推荐模块消费）
  输出/图表/11_*.png
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PALETTE, SRC_DIR, TAB_DIR, save_fig, setup_style

import matplotlib.pyplot as plt
import seaborn as sns

setup_style()
LOG: list[str] = []


def log(m: str) -> None:
    print(m)
    LOG.append(m)


def build_profile() -> pd.DataFrame:
    log("=" * 78)
    log("Stage 3  用户画像构建")
    log("=" * 78)
    tags = pd.read_csv(os.path.join(TAB_DIR, "12_用户标签结果.csv"))
    item_tags = pd.read_csv(os.path.join(TAB_DIR, "13_物品标签结果.csv"))
    media = pd.read_csv(os.path.join(SRC_DIR, "clean_media.csv"),
                        parse_dates=["origin_time", "end_time"])
    log(f"  读入：用户标签 {len(tags):,} 行、物品标签 {len(item_tags):,} 行、"
        f"收视明细 {len(media):,} 行")

    itag = item_tags.set_index("物品名称")[["内容形态", "题材", "热度等级",
                                            "观看用户数", "总时长分钟"]].to_dict("index")
    media = media.copy()
    media["内容形态"] = media["item_clean"].map(lambda x: itag.get(x, {}).get("内容形态", "其他"))
    media["题材"] = media["item_clean"].map(lambda x: itag.get(x, {}).get("题材", "其他"))

    # ---- 3.1 用户 → 内容清单（按观看时长排序的前 N 个物品） ----
    TOPN = 10
    per_user_items = (media.groupby(["phone_no", "item_clean"])
                      .agg(观看时长分钟=("watch_sec", lambda s: s.sum() / 60),
                           观看次数=("watch_sec", "size"),
                           内容形态=("内容形态", "first"),
                           题材=("题材", "first"),
                           代表频道=("station_norm", "first"),
                           最近观看=("origin_time", "max"))
                      .reset_index())
    per_user_items = per_user_items.sort_values(
        ["phone_no", "观看时长分钟"], ascending=[True, False])
    top_items = (per_user_items.groupby("phone_no")
                 .head(TOPN)
                 .groupby("phone_no")
                 .apply(lambda g: [{"物品": r["item_clean"],
                                    "时长分钟": round(float(r["观看时长分钟"]), 1),
                                    "次数": int(r["观看次数"]),
                                    "形态": r["内容形态"], "题材": r["题材"],
                                    "频道": r["代表频道"]}
                                   for _, r in g.iterrows()], include_groups=False))
    log(f"  用户-物品明细：{len(per_user_items):,} 条")

    # ---- 3.2 用户 → 题材/形态/频道画像 ----
    genre_prof = (media.groupby(["phone_no", "题材"])["watch_sec"].sum()
                  .reset_index())
    shape_prof = (media.groupby(["phone_no", "内容形态"])["watch_sec"].sum()
                  .reset_index())
    chan_prof = (media.groupby(["phone_no", "station_norm"])["watch_sec"].sum()
                 .reset_index())

    profiles = []
    for _, row in tags.iterrows():
        uid = row["用户ID"]
        gp = genre_prof[genre_prof["phone_no"] == uid].sort_values("watch_sec", ascending=False)
        sp = shape_prof[shape_prof["phone_no"] == uid].sort_values("watch_sec", ascending=False)
        cp = chan_prof[chan_prof["phone_no"] == uid].sort_values("watch_sec", ascending=False)
        gtot = gp["watch_sec"].sum() or 1
        stot = sp["watch_sec"].sum() or 1

        p = {
            "用户ID": uid,
            # 概览
            "用户等级": row["用户等级"], "用户价值分层": row["用户价值分层"],
            "活跃分层": row["活跃分层"], "消费分层": row["消费分层"],
            "主营模式": row["主营模式"],
            "月均消费": row["月均消费"], "年消费额": row["年消费额"],
            "在用产品": row["在用产品"],
            "观看时长分钟": row["观看时长分钟"], "日均观看分钟": row["日均观看分钟"],
            "观看天数": row["观看天数"], "观看物品数": row["观看物品数"],
            "观看频道数": row["观看频道数"],
            "晚间占比": row["晚间占比"], "周末占比": row["周末占比"],
            # 兴趣
            "首要题材": row["首要题材"], "兴趣标签": row["兴趣标签"],
            "首选内容形态": row["首选内容形态"],
            "兴趣集中度": row["兴趣集中度"], "题材覆盖数": row["题材覆盖数"],
            "兴趣集中度分层": row["兴趣集中度分层"], "题材广度分层": row["题材广度分层"],
            "主导频道": row["主导频道"], "主导频道占比": row["主导频道占比"],
            # 明细
            "题材画像": {r["题材"]: round(float(r["watch_sec"] / gtot), 4)
                          for _, r in gp.head(6).iterrows()},
            "形态画像": {r["内容形态"]: round(float(r["watch_sec"] / stot), 4)
                          for _, r in sp.head(4).iterrows()},
            "频道画像": {r["station_norm"]: round(float(r["watch_sec"]), 1)
                          for _, r in cp.head(6).iterrows()},
            "内容清单": top_items.get(uid, []),
        }
        # 自然语言摘要
        top_genre = list(p["题材画像"].items())[:2]
        gtxt = "、".join(f"{k}({v:.0%})" for k, v in top_genre)
        p["画像摘要"] = (
            f"{p['用户价值分层']}·{p['活跃分层']}用户，以{p['首选内容形态']}为主，"
            f"偏好{gtxt}；主要观看{p['主导频道']}(占{p['主导频道占比']:.0%})，"
            f"月均消费{p['月均消费']:.1f}元，观看{p['观看物品数']}个不同内容。")
        profiles.append(p)

    prof = pd.DataFrame(profiles)

    # ---- 3.3 输出画像表（明细列以 JSON 字符串保存） ----
    out = prof.copy()
    for c in ["题材画像", "形态画像", "频道画像", "内容清单"]:
        out[c] = out[c].apply(json.dumps, ensure_ascii=False)
    out.to_csv(os.path.join(TAB_DIR, "14_用户画像表.csv"), index=False, encoding="utf-8-sig")
    log(f"  用户画像表：{len(out):,} 行 × {out.shape[1]} 列")

    # ---- 3.4 输出 JSON（供推荐模块消费） ----
    payload = {
        "用户画像": {
            str(r["用户ID"]): {
                "用户价值分层": r["用户价值分层"], "活跃分层": r["活跃分层"],
                "消费分层": r["消费分层"], "首要题材": r["首要题材"],
                "首选内容形态": r["首选内容形态"],
                "题材画像": r["题材画像"], "形态画像": r["形态画像"],
                "频道画像": r["频道画像"], "兴趣集中度": float(r["兴趣集中度"]),
                "已看物品": [c["物品"] for c in r["内容清单"]],
            } for _, r in prof.iterrows()
        }
    }
    with open(os.path.join(SRC_DIR, "user_profile.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    log("  画像 JSON 已输出")

    # ---- 3.5 画像样例解读 ----
    samples = (prof.sort_values("观看时长分钟", ascending=False)
               .head(5)[["用户ID", "用户价值分层", "活跃分层", "消费分层",
                         "首选内容形态", "首要题材", "主导频道", "观看时长分钟",
                         "月均消费", "画像摘要"]])
    samples.to_csv(os.path.join(TAB_DIR, "15_画像样例解读.csv"), index=False,
                   encoding="utf-8-sig")
    return prof, samples


def make_profile_figs(prof: pd.DataFrame) -> None:
    log("\n【生成画像图表】")

    # 图11：价值分层 × 内容形态 分布
    fig, ax = plt.subplots(figsize=(11.4, 5.0))
    shapes = prof["首选内容形态"].value_counts().head(6).index.tolist()
    shapes = [s for s in ["电影", "电视剧", "综艺", "新闻", "体育", "生活服务"]
              if s in set(prof["首选内容形态"])]
    ct = pd.crosstab(prof["用户价值分层"], prof["首选内容形态"])
    ct = ct.reindex(columns=shapes).fillna(0)
    order = [c for c in ["高价值", "中价值", "低价值"] if c in ct.index]
    ct = ct.loc[order]
    sns.heatmap(ct, cmap=sns.light_palette("#257de0", as_cmap=True), ax=ax,
                annot=True, fmt="d", linewidths=0.6, linecolor="white",
                cbar_kws={"label": "用户数"}, annot_kws={"fontsize": 10})
    ax.set_xlabel("首选内容形态"); ax.set_ylabel("用户价值分层")
    ax.set_title("用户价值分层 × 首选内容形态 分布")
    ax.grid(False)
    save_fig(fig, "11_价值分层内容形态.png")

    # 图12：题材兴趣分布（全体用户聚合）
    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    agg = {}
    for _, r in prof.iterrows():
        for k, v in r["题材画像"].items():
            agg[k] = agg.get(k, 0) + v
    s = pd.Series(agg).sort_values(ascending=False).head(14).sort_values()
    ax.barh(s.index, s.values, color="#257de0", height=0.66)
    ax.set_xlabel("用户平均兴趣权重（Top-N 题材占比合计）")
    ax.set_title("全体用户题材兴趣画像分布")
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(s.values):
        ax.text(v + s.max() * 0.012, i, f"{v:.0f}", va="center", fontsize=9)
    save_fig(fig, "12_题材兴趣画像分布.png")

    # 图13：活跃度 vs 消费 散点
    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    tiers = ["高价值", "中价值", "低价值"]
    cols = {"高价值": PALETTE["s1"], "中价值": PALETTE["s2"], "低价值": PALETTE["s3"]}
    for t in tiers:
        s = prof[prof["用户价值分层"] == t]
        ax.scatter(s["日均观看分钟"], s["月均消费"], s=16, alpha=0.45,
                   color=cols.get(t, "#999999"), edgecolors="none", label=f"{t}（{len(s)}人）")
    ax.set_xlabel("日均观看时长（分钟）")
    ax.set_ylabel("月均消费（元）")
    ax.set_title("用户活跃度与消费的关系")
    ax.legend(markerscale=2.2, loc="upper left")
    ax.grid(True, linewidth=0.6)
    save_fig(fig, "13_活跃度消费散点.png")


def main() -> None:
    prof, samples = build_profile()
    make_profile_figs(prof)
    log("\n【画像样例】")
    for _, r in samples.head(3).iterrows():
        log(f"  用户 {r['用户ID']}: {r['画像摘要']}")
    with open(os.path.join(TAB_DIR, "03_画像日志.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    log("\n[Stage 3 完成]")


if __name__ == "__main__":
    main()
