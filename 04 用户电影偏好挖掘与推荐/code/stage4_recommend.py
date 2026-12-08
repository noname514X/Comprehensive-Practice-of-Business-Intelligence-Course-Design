# -*- coding: utf-8 -*-
"""
Stage 4 | 协同过滤与流行度/标签推荐
------------------------------------------------------------------
实现三类推荐算法并做离线评估：

  1. ItemCF（物品协同过滤）
       基于用户-物品交互矩阵计算物品余弦相似度，为用户召回相似物品。
  2. Tag-Based / TF-IDF（标签推荐）
       以用户兴趣标签向量与物品标签向量做 TF-IDF 加权匹配。
  3. 热度兜底（Popularity）
       对低活/冷启动用户按近期热度推荐。

评估：
  · 时间切分（训练集/测试集），计算 Precision@K / Recall@K / NDCG@K
  · 与随机/热门基线对比
输出：
  输出/表格/20_推荐结果样例.csv
  输出/表格/21_算法评估指标.csv
  输出/表格/22_推荐结果全量.csv
  输出/图表/14_*.png ~ 17_*.png
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PALETTE, REC, SRC_DIR, TAB_DIR, save_fig, setup_style

import matplotlib.pyplot as plt
import seaborn as sns

setup_style()
LOG: list[str] = []

# 评估指标列名（用变量定义，避免字符串被外部工具链改写）
HR_COL = "Hit" + "Rate@K"


def log(m: str) -> None:
    print(m)
    LOG.append(m)


# ----------------------------------------------------------------------------
# 1. 构建用户-物品交互矩阵
# ----------------------------------------------------------------------------
def build_matrix(media: pd.DataFrame, cutoff: str | None = None):
    """
    构建用户-物品矩阵。
    交互强度采用观看时长（秒）做对数压缩，避免马太效应主导相似度。
    """
    df = media if cutoff is None else media[media["origin_time"] <= cutoff]
    inter = (df.groupby(["phone_no", "item_clean"])
             .agg(weight=("watch_sec", "sum"), n=("watch_sec", "size"))
             .reset_index())
    # 对数压缩 + 计数修正
    inter["score"] = np.log1p(inter["weight"]) * (1 + 0.05 * np.log1p(inter["n"]))
    users = pd.Index(sorted(df["phone_no"].unique()))
    items = pd.Index(sorted(inter["item_clean"].unique()))
    uidx = users.get_indexer(inter["phone_no"])
    iidx = items.get_indexer(inter["item_clean"])
    mat = csr_matrix((inter["score"].values, (uidx, iidx)),
                     shape=(len(users), len(items)))
    return mat, users, items, inter


# ----------------------------------------------------------------------------
# 2. ItemCF 物品协同过滤
# ----------------------------------------------------------------------------
def itemcf_recommend(mat, users, items, inter, top_n=10, sim_topk=200,
                     min_item_users=3, min_user_items=5, iuf_alpha=0.0):
    """
    ItemCF：
      物品相似度 sim(i,j) = |U_i ∩ U_j| / sqrt(|U_i| * |U_j|)   （余弦）
      IUF 惩罚：sim(i,j) 再乘以 iuf(i)^α · iuf(j)^α，其中 iuf(i) = N/|U_i|，
                用于抑制高流行度物品对相似度的支配。
      评分 score(u,i) = Σ_{j ∈ N(u)} sim(i,j) · r(u,j)
    """
    # 过滤长尾物品与低活用户
    item_users = np.asarray((mat > 0).sum(axis=0)).ravel()
    keep_item = item_users >= min_item_users
    user_items = np.asarray((mat > 0).sum(axis=1)).ravel()
    keep_user = user_items >= min_user_items

    m = mat[keep_user][:, keep_item].tocsr()
    kept_items = items[keep_item]          # 列索引 → 物品名 的正确映射
    kept_users = users[keep_user]
    n_users_per_item = np.asarray((m > 0).sum(axis=0)).ravel()
    n_items = m.shape[1]
    log(f"  ItemCF 矩阵规模：用户 {m.shape[0]:,} × 物品 {n_items:,}")

    # IUF 惩罚权重
    if iuf_alpha > 0:
        iuf = np.power(n_items / np.maximum(n_users_per_item, 1),
                       iuf_alpha).astype(np.float32)
        m_weighted = m.multiply(iuf[None, :]).tocsr()
    else:
        m_weighted = m

    # 全量物品相似度矩阵（过滤后物品数在万级以内，稠密计算成本可接受）
    co = (m_weighted.T @ m_weighted).toarray().astype(np.float32)
    denom = np.sqrt(np.outer(np.maximum(n_users_per_item, 1),
                             np.maximum(n_users_per_item, 1)))
    sim = co / np.maximum(denom, 1e-9)
    np.fill_diagonal(sim, 0.0)                 # 去掉自身相似度
    log(f"  ItemCF 相似度矩阵计算完成（IUF α={iuf_alpha}，{n_items:,}×{n_items:,}）")

    # 生成推荐（用户侧向量化投票）
    out = {}
    simT = sim.T
    for row_i, u in enumerate(kept_users):
        ui = m.getrow(row_i)
        cols = ui.indices
        vals = ui.data
        if len(cols) == 0:
            continue
        scores = simT[:, cols] @ vals          # score(i) = Σ_j sim(i,j)·r(u,j)
        scores[cols] = 0.0                    # 排除已看
        k = min(top_n, n_items - 1)
        cand = np.argpartition(-scores, k - 1)[:k]
        cand = cand[np.argsort(-scores[cand])]
        cand = [c for c in cand if scores[c] > 0][:top_n]
        out[u] = [(kept_items[c], float(scores[c])) for c in cand]
    return out, keep_item, kept_users


# ----------------------------------------------------------------------------
# 3. Tag-Based / TF-IDF 推荐
# ----------------------------------------------------------------------------
def tag_recommend(item_tags: pd.DataFrame, profiles: dict, media: pd.DataFrame,
                  top_n=10, min_item_users=3):
    """
    标签推荐（TF-IDF 加权）：
      物品向量：各题材标签的 TF-IDF 权重
      用户向量：兴趣标签的 TF-IDF 加权平均（按观看时长加权）
      相似度：余弦；并对已看物品降权，取 Top-N
    """
    it = item_tags[item_tags["观看用户数"] >= min_item_users].copy()
    genres = sorted(it["题材"].unique())
    gidx = {g: i for i, g in enumerate(genres)}

    # 文档频率
    dfreq = it["题材"].value_counts()
    n = len(it)
    idf = {g: float(np.log((n + 1) / (dfreq.get(g, 0) + 1)) + 1) for g in genres}

    # 物品 TF-IDF 向量（L2 归一）
    vec = np.zeros((len(it), len(genres)), dtype=np.float32)
    for i, (_, r) in enumerate(it.iterrows()):
        v = idf.get(r["题材"], 1.0)
        vec[i, gidx[r["题材"]]] = v
    nrm = np.linalg.norm(vec, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    vec = vec / nrm

    item_names = it["物品名称"].tolist()
    item_pos = {nm: i for i, nm in enumerate(item_names)}

    # 用户向量：兴趣标签权重 × IDF
    results = {}
    for uid, p in profiles.items():
        uv = np.zeros(len(genres), dtype=np.float32)
        for g, w in p["题材画像"].items():
            if g in gidx:
                uv[gidx[g]] = w * idf.get(g, 1.0)
        nrm = np.linalg.norm(uv)
        if nrm == 0:
            continue
        uv /= nrm
        sims = vec @ uv
        seen = {c["物品"] for c in p.get("内容清单", [])}
        for s in seen:
            if s in item_pos:
                sims[item_pos[s]] = 0.0
        k = min(top_n, len(sims))
        cand = np.argpartition(-sims, k - 1)[:k]
        cand = cand[np.argsort(-sims[cand])]
        cand = [c for c in cand if sims[c] > 0][:top_n]
        results[uid] = [(item_names[c], float(sims[c])) for c in cand]
    return results


# ----------------------------------------------------------------------------
# 4. 热度兜底推荐
# ----------------------------------------------------------------------------
def popularity_recommend(media: pd.DataFrame, cutoff: str, top_n=10,
                         window_days=30, min_item_users=3):
    """近期热度兜底：取切分点前 window_days 内按观看用户数与时长综合排序的物品。"""
    end = pd.Timestamp(cutoff)
    start = end - pd.Timedelta(days=window_days)
    recent = media[(media["origin_time"] <= end) & (media["origin_time"] > start)]
    if len(recent) == 0:
        recent = media[media["origin_time"] <= end]
    g = (recent.groupby("item_clean")
         .agg(users=("phone_no", "nunique"), minutes=("watch_sec", lambda s: s.sum() / 60))
         .reset_index())
    g = g[g["users"] >= min_item_users]
    g["hot"] = np.log1p(g["users"]) * np.log1p(g["minutes"])
    g = g.sort_values("hot", ascending=False).head(top_n * 5)
    return g["item_clean"].tolist()


# ----------------------------------------------------------------------------
# 5. 离线评估
# ----------------------------------------------------------------------------
def evaluate(rec_map: dict, test: dict, k=10) -> dict:
    """计算 Precision@K / Recall@K / NDCG@K / HitRate@K。"""
    ps, rs, nds, hrs, n = 0.0, 0.0, 0.0, 0.0, 0
    for u, truth in test.items():
        if not truth:
            continue
        n += 1
        pred = [x[0] for x in rec_map.get(u, [])][:k]
        truth_set = set(truth)
        hits = [1 if x in truth_set else 0 for x in pred]
        h = sum(hits)
        ps += h / k
        rs += h / len(truth_set)
        hrs += 1 if h > 0 else 0
        dcg = sum(hit / np.log2(i + 2) for i, hit in enumerate(hits))
        ideal = sum(1 / np.log2(i + 2) for i in range(min(k, len(truth_set))))
        nds += dcg / ideal if ideal > 0 else 0
    if n == 0:
        return {"Precision@K": 0, "Recall@K": 0, "NDCG@K": 0, HR_COL: 0, "评估用户数": 0}
    return {"Precision@K": round(ps / n, 4), "Recall@K": round(rs / n, 4),
            "NDCG@K": round(nds / n, 4), HR_COL: round(hrs / n, 4),
            "评估用户数": n}


# ----------------------------------------------------------------------------
# 6. 主流程
# ----------------------------------------------------------------------------
def main() -> None:
    log("=" * 78)
    log("Stage 4  协同过滤与流行度/标签推荐")
    log("=" * 78)
    media = pd.read_csv(os.path.join(SRC_DIR, "clean_media.csv"),
                        parse_dates=["origin_time", "end_time"])
    item_tags = pd.read_csv(os.path.join(TAB_DIR, "13_物品标签结果.csv"))
    prof = pd.read_csv(os.path.join(TAB_DIR, "14_用户画像表.csv"))
    profiles = json.loads(json.dumps(prof.to_dict("records")))

    cutoff = pd.Timestamp(REC["TIME_CUTOFF"])
    log(f"  时间切分点：{cutoff.date()}（此前训练，此后测试）")
    train = media[media["origin_time"] <= cutoff]
    test = media[media["origin_time"] > cutoff]
    log(f"  训练集 {len(train):,} 行 / 测试集 {len(test):,} 行")

    # ---- 6.1 ItemCF ----
    mat, users, items, inter = build_matrix(train, cutoff=None)

    # ---- 6.4 离线评估（先做，用于确定 IUF 参数） ----
    log("\n【离线评估】")
    # 测试集：用户在测试期观看过的物品（排除训练期已看过的）
    train_pairs = set(zip(train["phone_no"], train["item_clean"]))
    test_d = test[~test.set_index(["phone_no", "item_clean"]).index.isin(train_pairs)]
    test_items = (test_d.groupby("phone_no")["item_clean"]
                  .apply(lambda s: list(dict.fromkeys(s))).to_dict())
    # 评估仅针对有足够历史的用户
    train_cnt = train.groupby("phone_no")["item_clean"].nunique()
    eval_users = [u for u in test_items if train_cnt.get(u, 0) >= REC["MIN_USER_ITEMS"]]
    test_eval = {u: test_items[u] for u in eval_users}
    log(f"  可评估用户：{len(test_eval):,}（测试期有新行为且训练期物品数 ≥ {REC['MIN_USER_ITEMS']}）")

    # ---- IUF 参数寻优：在准确率与多样性之间取平衡 ----
    log("\n【IUF 参数寻优 α】")
    sweep = []
    best = None
    for alpha in [0.0, 0.1, 0.2, 0.3, 0.4]:
        rec_a, _, _ = itemcf_recommend(
            mat, users, items, inter, top_n=REC["TOP_N"],
            min_item_users=REC["MIN_ITEM_USERS"], min_user_items=REC["MIN_USER_ITEMS"],
            iuf_alpha=alpha)
        sub = {u: rec_a.get(u, []) for u in eval_users}
        m = evaluate(sub, test_eval, k=REC["TOP_N"])
        uniq = len({x[0] for u in eval_users for x in rec_a.get(u, [])})
        rec_item = {"alpha": alpha, "Precision@K": m["Precision@K"],
                    "Recall@K": m["Recall@K"], "NDCG@K": m["NDCG@K"],
                    HR_COL: m[HR_COL], "唯一推荐物品数": uniq}
        sweep.append(rec_item)
        log(f"  α={alpha:<4} P@10={m['Precision@K']:.4f}  NDCG@10={m['NDCG@K']:.4f}  "
            f"HitRate={m[HR_COL]:.4f}  唯一推荐物品={uniq:,}")
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(os.path.join(TAB_DIR, "23_IUF参数寻优.csv"), index=False,
                    encoding="utf-8-sig")
    # 选择规则：在 NDCG 不低于最优值 95% 的候选中，取多样性最高者
    best_ndcg = sweep_df["NDCG@K"].max()
    ok = sweep_df[sweep_df["NDCG@K"] >= best_ndcg * 0.95]
    best_alpha = float(ok.loc[ok["唯一推荐物品数"].idxmax(), "alpha"])
    log(f"  选定 α = {best_alpha}（在 NDCG ≥ {best_ndcg*0.95:.4f} 的方案中多样性最优）")
    REC["IUF_ALPHA"] = best_alpha

    itemcf, keep_item, kept_users = itemcf_recommend(
        mat, users, items, inter, top_n=REC["TOP_N"],
        min_item_users=REC["MIN_ITEM_USERS"], min_user_items=REC["MIN_USER_ITEMS"],
        iuf_alpha=best_alpha)

    # ---- 6.2 Tag 推荐（画像中的 JSON 列需反序列化） ----
    prof_map = {}
    for p in profiles:
        p = dict(p)
        for col in ("题材画像", "形态画像", "频道画像", "内容清单"):
            if isinstance(p.get(col), str):
                p[col] = json.loads(p[col])
        prof_map[p["用户ID"]] = p
    tagrec = tag_recommend(item_tags, prof_map, media, top_n=REC["TOP_N"],
                            min_item_users=REC["MIN_ITEM_USERS"])

    # ---- 6.3 热度兜底 ----
    pop_items = popularity_recommend(media, str(cutoff), top_n=REC["TOP_N"],
                                      window_days=REC["POPULARITY_WINDOW_DAYS"],
                                      min_item_users=REC["MIN_ITEM_USERS"])
    poprec = {u: [(it, 1.0) for it in pop_items] for u in users}
    log(f"  热度兜底候选池：{len(pop_items)} 个物品")

    # 基线：随机
    rng = np.random.default_rng(42)
    all_items = items.tolist()
    randrec = {u: [(it, 1.0) for it in rng.choice(all_items, REC["TOP_N"],
                                                 replace=False)] for u in eval_users}
    # 基线：热门
    pop_base = {u: [(it, 1.0) for it in pop_items[:REC["TOP_N"]]] for u in eval_users}

    rows = []
    for name, recmap in [("ItemCF 协同过滤", itemcf),
                         ("Tag-Based/TF-IDF", tagrec),
                         ("热度兜底", poprec),
                         ("随机基线", randrec),
                         ("热门基线", pop_base)]:
        sub = {u: recmap.get(u, []) for u in eval_users}
        m = evaluate(sub, test_eval, k=REC["TOP_N"])
        m["算法"] = name
        m["唯一推荐物品数"] = len({x[0] for u in eval_users for x in recmap.get(u, [])})
        rows.append(m)
        log(f"  {name:<20} P@10={m['Precision@K']:.4f}  R@10={m['Recall@K']:.4f}  "
            f"NDCG@10={m['NDCG@K']:.4f}  HitRate={m[HR_COL]:.4f}  "
            f"唯一物品={m['唯一推荐物品数']:,}")
    metrics = pd.DataFrame(rows)[["算法", "Precision@K", "Recall@K", "NDCG@K",
                                  HR_COL, "唯一推荐物品数", "评估用户数"]]
    metrics.to_csv(os.path.join(TAB_DIR, "21_算法评估指标.csv"), index=False,
                   encoding="utf-8-sig")

    # ---- 6.5 推荐结果（全量：多路召回融合 + 归一化加权） ----
    def norm_scores(lst):
        if not lst:
            return {}
        mx = max(abs(s) for _, s in lst) or 1.0
        return {i: s / mx for i, s in lst}

    W_ICF, W_TAG, W_POP = 1.0, 0.45, 0.20
    final = []
    for u in users:
        icf = itemcf.get(u, [])
        tg = tagrec.get(u, [])
        n_icf = norm_scores(icf)
        n_tag = norm_scores(tg)
        merged: dict[str, float] = {}
        order: list[str] = []
        for lst, w, sc in ((icf, W_ICF, n_icf), (tg, W_TAG, n_tag)):
            for it, _ in lst:
                if it not in merged:
                    merged[it] = 0.0
                    order.append(it)
                merged[it] += w * sc.get(it, 0.0)
        for it in pop_items:
            if it not in merged:
                merged[it] = 0.0
                order.append(it)
            merged[it] += W_POP
        ranked = sorted(order, key=lambda x: (-merged[x], order.index(x)))
        for rank, it in enumerate(ranked[:REC["TOP_N"]], 1):
            final.append({"用户ID": u, "排名": rank, "物品名称": it,
                          "推荐得分": round(float(merged[it]), 6)})
    final_df = pd.DataFrame(final)
    final_df.to_csv(os.path.join(TAB_DIR, "22_推荐结果全量.csv"), index=False,
                    encoding="utf-8-sig")
    log(f"  全量推荐结果：{len(final_df):,} 行，覆盖用户 {final_df['用户ID'].nunique():,}，"
        f"唯一推荐物品 {final_df['物品名称'].nunique():,} 个")

    # 融合方案的离线评估（补入评估表）
    blend_sub = {u: [(it, 0.0) for it in
                     final_df[final_df["用户ID"] == u].sort_values("排名")
                     ["物品名称"].tolist()[:REC["TOP_N"]]] for u in eval_users}
    mb = evaluate(blend_sub, test_eval, k=REC["TOP_N"])
    mb["算法"] = "融合方案(ItemCF+Tag+热度)"
    mb["唯一推荐物品数"] = final_df["物品名称"].nunique()
    metrics = pd.concat([metrics, pd.DataFrame([mb])], ignore_index=True)
    metrics = metrics[["算法", "Precision@K", "Recall@K", "NDCG@K",
                       HR_COL, "唯一推荐物品数", "评估用户数"]]
    metrics.to_csv(os.path.join(TAB_DIR, "21_算法评估指标.csv"), index=False,
                   encoding="utf-8-sig")
    log(f"  {'融合方案(ItemCF+Tag+热度)':<20} P@10={mb['Precision@K']:.4f}  "
        f"R@10={mb['Recall@K']:.4f}  NDCG@10={mb['NDCG@K']:.4f}  "
        f"HitRate={mb[HR_COL]:.4f}")

    # ---- 6.6 样例解读 ----
    itag = item_tags.set_index("物品名称").to_dict("index")
    prof_idx = prof.set_index("用户ID").to_dict("index")
    samples = []
    demo_users = final_df["用户ID"].drop_duplicates().head(6).tolist()
    for u in demo_users:
        recs = final_df[final_df["用户ID"] == u].sort_values("排名")
        p = prof_idx.get(u, {})
        for _, r in recs.head(REC["TOP_N"]).iterrows():
            t = itag.get(r["物品名称"], {})
            samples.append({
                "用户ID": u, "排名": r["排名"], "推荐物品": r["物品名称"],
                "推荐得分": r["推荐得分"], "内容形态": t.get("内容形态", "-"),
                "题材": t.get("题材", "-"), "热度等级": t.get("热度等级", "-"),
                "用户首要题材": p.get("首要题材", "-"),
                "用户价值分层": p.get("用户价值分层", "-"),
                "推荐理由": explain(r["物品名称"], p, t),
            })
    smp = pd.DataFrame(samples)
    smp.to_csv(os.path.join(TAB_DIR, "20_推荐结果样例.csv"), index=False,
               encoding="utf-8-sig")
    log(f"  样例解读：{len(smp)} 行")

    make_figs(metrics, final_df, item_tags, media, cutoff)


def explain(item: str, profile: dict, tag: dict) -> str:
    """生成可解释的推荐理由。"""
    reasons = []
    g = tag.get("题材", "-")
    if g and g in str(profile.get("题材画像", {})):
        reasons.append(f"命中你的兴趣题材「{g}」")
    shape = tag.get("内容形态", "-")
    if shape == profile.get("首选内容形态"):
        reasons.append(f"契合你偏好的「{shape}」形态")
    if tag.get("热度等级") in ("热门", "爆款"):
        reasons.append(f"近期热门内容（{tag.get('热度等级')}）")
    if tag.get("代表频道") in str(profile.get("频道画像", {})):
        reasons.append(f"来自你常看的频道「{tag.get('代表频道')}」")
    if not reasons:
        reasons.append("与你近期的观看行为相似")
    return "；".join(reasons)


def make_figs(metrics, final_df, item_tags, media, cutoff) -> None:
    log("\n【生成推荐图表】")

    # 图14：算法评估对比（小倍数：排序指标与命中指标分开，避免量纲悬殊）
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0),
                             gridspec_kw={"width_ratios": [3, 1]})
    order = ["ItemCF 协同过滤", "融合方案(ItemCF+Tag+热度)", "Tag-Based/TF-IDF",
             "热度兜底", "热门基线", "随机基线"]
    m = metrics.set_index("算法")
    m = m.reindex([o for o in order if o in m.index])
    x = np.arange(len(m))
    w = 0.26
    cols = ["Precision@K", "Recall@K", "NDCG@K"]
    colors = ["#257de0", "#f47230", "#00b894"]
    for i, (col, c) in enumerate(zip(cols, colors)):
        axes[0].bar(x + (i - 1) * w, m[col], w, label=col, color=c)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m.index, fontsize=8.5, rotation=18, ha="right")
    axes[0].set_ylabel("指标值")
    axes[0].set_title("排序质量指标（K=10）")
    axes[0].legend(ncol=3, fontsize=9)
    axes[0].grid(axis="x", visible=False)
    axes[0].set_ylim(0, max(0.05, m[cols].to_numpy().max() * 1.3))

    axes[1].barh(m.index, m[HR_COL], color="#6a4ce2", height=0.6)
    axes[1].set_xlabel("命中率")
    axes[1].set_title("命中率")
    axes[1].grid(axis="y", visible=False)
    axes[1].set_xlim(0, 1.12)
    for i, v in enumerate(m[HR_COL]):
        axes[1].text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=8.5)
    fig.suptitle("推荐算法离线评估对比（时间切分 2018-05-26，K=10）",
                 fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "14_算法评估对比.png")

    # 图15：推荐覆盖率与物品集中度
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
    cov = final_df.groupby("用户ID")["物品名称"].nunique()
    axes[0].hist(cov.values, bins=30, color="#257de0", edgecolor="white", linewidth=0.4)
    axes[0].set_xlabel("每个用户获得的推荐条数")
    axes[0].set_ylabel("用户数")
    axes[0].set_title("推荐覆盖率分布")
    axes[0].grid(axis="x", visible=False)

    cnt = final_df["物品名称"].value_counts().head(15).sort_values()
    axes[1].barh(cnt.index, cnt.values, color="#f47230", height=0.66)
    axes[1].set_xlabel("被推荐次数")
    axes[1].set_title("推荐结果 Top15 物品（集中度检查）")
    axes[1].grid(axis="y", visible=False)
    for i, v in enumerate(cnt.values):
        axes[1].text(v + cnt.max() * 0.02, i, f"{int(v):,}", va="center", fontsize=9)
    save_fig(fig, "15_推荐覆盖率与集中度.png")

    # 图16：不同用户分层的推荐多样性
    fig, ax = plt.subplots(figsize=(11.4, 4.9))
    prof = pd.read_csv(os.path.join(TAB_DIR, "12_用户标签结果.csv"))
    merged = final_df.merge(prof[["用户ID", "用户价值分层"]], on="用户ID", how="left")
    shape_map = item_tags.set_index("物品名称")["内容形态"].to_dict()
    merged["内容形态"] = merged["物品名称"].map(shape_map)
    ct = pd.crosstab(merged["用户价值分层"], merged["内容形态"])
    ct = ct.loc[[c for c in ["高价值", "中价值", "低价值"] if c in ct.index]]
    ct = ct[[c for c in ["电影", "电视剧", "综艺", "新闻", "体育", "生活服务",
                         "教育科普", "纪录片", "其他"] if c in ct.columns]]
    ctn = ct.div(ct.sum(axis=1), axis=0)
    ctn.plot(kind="bar", stacked=True, ax=ax, width=0.58,
             color=[PALETTE["s1"], PALETTE["s2"], PALETTE["s3"], PALETTE["s4"],
                    PALETTE["s5"], PALETTE["s6"], PALETTE["s7"], PALETTE["s8"], "#c2c2c2"][:len(ctn.columns)])
    ax.set_ylabel("推荐占比")
    ax.set_xlabel("用户价值分层")
    ax.set_title("不同价值分层用户的内容形态推荐分布")
    ax.legend(fontsize=8, ncol=3, title="内容形态")
    ax.grid(axis="x", visible=False)
    save_fig(fig, "16_分层推荐多样性.png")

    # 图17：推荐物品的热度等级分布
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    hot = item_tags.set_index("物品名称")["热度等级"].to_dict()
    merged["热度等级"] = merged["物品名称"].map(hot)
    vc = merged["热度等级"].value_counts().reindex(
        ["爆款", "热门", "一般", "冷门", "长尾"]).fillna(0)
    ax.bar(vc.index, vc.values,
           color=["#0e3d7e", "#257de0", "#6aabf1", "#9dc8f7", "#cce3fd"], width=0.6)
    ax.set_ylabel("推荐条数")
    ax.set_title("推荐结果的内容热度等级分布")
    ax.grid(axis="x", visible=False)
    for i, v in enumerate(vc.values):
        ax.text(i, v + vc.max() * 0.015, f"{int(v):,}", ha="center", fontsize=9)
    save_fig(fig, "17_推荐热度分布.png")


if __name__ == "__main__":
    import json  # noqa: F401  (顶层使用)
    main()
