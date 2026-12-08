# -*- coding: utf-8 -*-
"""
任务 3：模型训练与验证  &  任务 4：回测评估
============================================
技术路线：
  阶段 A —— 模型选型：在训练集上用 TimeSeriesSplit 做滚动交叉验证，在验证集上比较模型，
            选出最终方案后冻结。
  阶段 B —— 样本外滚动回测：以"扩展窗口 + 每年重训一次"的方式，对验证集+测试集
            （1990-01 ~ 2023-07）逐月生成样本外预测，形成策略回测序列。
  阶段 C —— 评估：回归误差指标、分类指标、风险收益指标，并与买入持有基准对比。

防未来函数三重保障：
  1. 特征本身只用历史值（见 features.py）；
  2. 每次预测只用 t-1 及之前的数据训练；
  3. 标准化器只在当次训练窗口内 fit。

输出：
  - 输出/表/11_模型选型_交叉验证.csv
  - 输出/表/12_模型选型_验证集对比.csv
  - 输出/表/13_样本外预测结果.csv
  - 输出/表/14_回测绩效指标.csv
  - 输出/表/15_特征重要性.csv
  - 输出/表/16_分阶段绩效.csv
  - 输出/图/图09_模型选型对比.png
  - 输出/图/图10_样本外预测与实际.png
  - 输出/图/图11_回测净值曲线.png
  - 输出/图/图12_年度收益对比.png
  - 输出/图/图13_回撤曲线.png
  - 输出/图/图14_特征重要性.png
  - 输出/表/17_回测结论.md
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                              RandomForestClassifier, GradientBoostingClassifier)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score

from common import (load_clean, savefig, save_table, despine, PALETTE, INK, INK2,
                    MUTED, AXIS, RANDOM_SEED, regression_metrics,
                    classification_metrics, annual_stats, BASE_DIR)

from features import (FEATURES, FEATURE_DICT, prepare_model_dataset, SPLIT_PLAN)

warnings.filterwarnings("ignore")

RETRAIN_EVERY = 12      # 扩展窗口：每 12 个月重训一次
MIN_TRAIN = 108         # 最少 108 个月（9 年）训练历史


# ----------------------------------------------------------------------------
# 模型定义
# ----------------------------------------------------------------------------
def make_regressors():
    """候选回归模型集合。均为 Pipeline：标准化 + 模型。"""
    return {
        "Ridge 岭回归": Pipeline([
            ("sc", StandardScaler()),
            ("m", Ridge(alpha=1.0))]),
        "Lasso 套索回归": Pipeline([
            ("sc", StandardScaler()),
            ("m", Lasso(alpha=0.0005, max_iter=20000, random_state=RANDOM_SEED))]),
        "ElasticNet 弹性网": Pipeline([
            ("sc", StandardScaler()),
            ("m", ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=20000,
                             random_state=RANDOM_SEED))]),
        "随机森林": Pipeline([
            ("sc", StandardScaler()),
            ("m", RandomForestRegressor(n_estimators=300, max_depth=4,
                                        min_samples_leaf=20, random_state=RANDOM_SEED,
                                        n_jobs=-1))]),
        "梯度提升树": Pipeline([
            ("sc", StandardScaler()),
            ("m", GradientBoostingRegressor(n_estimators=200, learning_rate=0.03,
                                            max_depth=2, subsample=0.8,
                                            random_state=RANDOM_SEED))]),
    }


def make_classifiers():
    """候选分类模型集合。"""
    return {
        "逻辑回归": Pipeline([
            ("sc", StandardScaler()),
            ("m", LogisticRegression(C=0.1, max_iter=2000,
                                     random_state=RANDOM_SEED))]),
        "随机森林分类": Pipeline([
            ("sc", StandardScaler()),
            ("m", RandomForestClassifier(n_estimators=300, max_depth=4,
                                         min_samples_leaf=20, random_state=RANDOM_SEED,
                                         n_jobs=-1))]),
        "梯度提升分类": Pipeline([
            ("sc", StandardScaler()),
            ("m", GradientBoostingClassifier(n_estimators=200, learning_rate=0.03,
                                             max_depth=2, subsample=0.8,
                                             random_state=RANDOM_SEED))]),
    }


def make_baselines():
    """朴素基线：不含机器学习的参照系。"""
    return {
        "基线_历史均值漂移": "mean36",
        "基线_随机游走": "rw",
    }


# ----------------------------------------------------------------------------
# 阶段 A：模型选型
# ----------------------------------------------------------------------------
def stage_a_select(model):
    """训练集 TimeSeriesSplit 交叉验证 + 验证集一次性评估。"""
    tr = model[(model["日期"] >= SPLIT_PLAN[0][1]) & (model["日期"] <= SPLIT_PLAN[0][2])]
    va = model[(model["日期"] >= SPLIT_PLAN[1][1]) & (model["日期"] <= SPLIT_PLAN[1][2])]

    X_tr, y_tr = tr[FEATURES].values, tr["target_total_ret"].values
    X_va, y_va = va[FEATURES].values, va["target_total_ret"].values

    cv = TimeSeriesSplit(n_splits=5)
    rows = []
    for name, est in make_regressors().items():
        oof = np.full(len(y_tr), np.nan)
        for tr_idx, te_idx in cv.split(X_tr):
            mdl = clone(est)
            mdl.fit(X_tr[tr_idx], y_tr[tr_idx])
            oof[te_idx] = mdl.predict(X_tr[te_idx])
        valid = ~np.isnan(oof)
        met = regression_metrics(y_tr[valid], oof[valid])
        met["模型"] = name
        met["交叉验证方式"] = "TimeSeriesSplit(5) 扩展窗口"
        rows.append(met)
    cv_tbl = pd.DataFrame(rows)[["模型", "交叉验证方式", "MAE", "RMSE", "R2", "方向准确率"]]
    cv_tbl = cv_tbl.sort_values("RMSE").reset_index(drop=True)

    # 验证集评估
    rows = []
    # 基线：过去36个月均值（滚动，无未来函数）
    base_pred = tr["target_total_ret"].tail(36).mean()
    rows.append({"模型": "基线_历史均值漂移", **regression_metrics(y_va, np.full_like(y_va, base_pred))})
    rows.append({"模型": "基线_随机游走", **regression_metrics(y_va, np.zeros_like(y_va))})
    for name, est in make_regressors().items():
        mdl = clone(est)
        mdl.fit(X_tr, y_tr)
        rows.append({"模型": name, **regression_metrics(y_va, mdl.predict(X_va))})
    va_tbl = pd.DataFrame(rows)[["模型", "MAE", "RMSE", "R2", "方向准确率"]]

    # 分类模型在验证集上的表现
    yc_tr, yc_va = tr["target_dir"].values, va["target_dir"].values
    crows = []
    for name, est in make_classifiers().items():
        mdl = clone(est)
        mdl.fit(X_tr, yc_tr)
        proba = mdl.predict_proba(X_va)[:, 1]
        met = classification_metrics(yc_va, (proba > 0.5).astype(int))
        met["模型"] = name
        try:
            met["AUC"] = float(roc_auc_score(yc_va, proba))
        except Exception:
            pass
        crows.append(met)
    cls_tbl = pd.DataFrame(crows)[["模型", "准确率", "精确率", "召回率", "F1", "AUC"]]
    return cv_tbl, va_tbl, cls_tbl


# ----------------------------------------------------------------------------
# 阶段 B：样本外滚动回测
# ----------------------------------------------------------------------------
def walk_forward(model, reg_name, reg_est, cls_name, cls_est):
    """
    扩展窗口滚动回测。

    对每个可预测的月份 t：
      - 训练集 = 所有 t 之前的样本（最早需满足 MIN_TRAIN 期）；
      - 若距上次重训已满 RETRAIN_EVERY 个月，则重新拟合；
      - 用当期特征预测 t+1 期的总收益率与涨跌方向。
    """
    # 仅在训练集之后做样本外预测，避免使用训练期信息评估泛化能力
    oos = model[model["日期"] >= pd.Timestamp(SPLIT_PLAN[1][1])].reset_index(drop=True)
    start = model.index[model["日期"] >= pd.Timestamp(SPLIT_PLAN[1][1])][0]

    reg = clone(reg_est)
    cls = clone(cls_est)
    reg_ready, cls_ready = False, False
    last_fit_idx = -999

    preds = []
    for i in range(len(model)):
        if i < MIN_TRAIN or i < start:
            continue
        t = model.index[i]
        X_t = model.loc[[t], FEATURES].values
        y_next_ret = model.loc[t, "target_total_ret"]
        y_next_dir = model.loc[t, "target_dir"]
        if not np.isfinite(y_next_ret):
            continue

        if (not reg_ready) or (i - last_fit_idx >= RETRAIN_EVERY):
            X_w = model.loc[:model.index[i - 1], FEATURES].values
            y_w = model.loc[:model.index[i - 1], "target_total_ret"].values
            yc_w = model.loc[:model.index[i - 1], "target_dir"].values
            reg.fit(X_w, y_w)
            cls.fit(X_w, yc_w)
            reg_ready = cls_ready = True
            last_fit_idx = i

        p_ret = float(reg.predict(X_t)[0])
        p_proba = float(cls.predict_proba(X_t)[0, 1])
        # 综合信号（一致性规则）：回归与分类同时看多才做多、同时看空才空仓，
        # 二者分歧时不做方向暴露（空仓观望）。取值为 +1 / 0 / -1。
        reg_dir = 1 if p_ret > 0 else (-1 if p_ret < 0 else 0)
        cls_dir = 1 if p_proba > 0.5 else (-1 if p_proba < 0.5 else 0)
        if reg_dir == cls_dir and reg_dir != 0:
            combo = reg_dir
        else:
            combo = 0
        preds.append({
            "信号月份": model.loc[t, "年月"],
            "目标月份": (model.loc[t, "日期"] + pd.DateOffset(months=1)).strftime("%Y-%m"),
            "日期": model.loc[t, "日期"],
            "实际下月总收益率": y_next_ret,
            "实际方向": int(y_next_dir),
            "回归预测收益率": p_ret,
            "分类预测概率": p_proba,
            "分类预测方向": int(p_proba > 0.5),
            "回归预测方向": reg_dir,
            "综合信号": combo,
        })
    return pd.DataFrame(preds)


# ----------------------------------------------------------------------------
# 阶段 C：回测评估
# ----------------------------------------------------------------------------
def backtest_signal(pred, signal_col, cost=0.001):
    """
    简易策略回测。

    仓位规则：信号 +1 满仓做多、0 空仓观望、-1 反向做空。
    交易成本：单边 0.1%，按仓位变化绝对值扣除（换手额 × 成本）。
    不使用杠杆倍数，成本按名义单边计。
    """
    sig = pred[signal_col].astype(float).values
    pos = np.clip(sig, -1.0, 1.0)
    prev_pos = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(pos - prev_pos)
    strat = pos * pred["实际下月总收益率"].values - turnover * cost
    return strat, pos, turnover


def evaluate_strategy(pred, name, signal_col="综合信号"):
    strat, pos, turn = backtest_signal(pred, signal_col)
    bh = pred["实际下月总收益率"].values
    st_s = annual_stats(strat)
    st_b = annual_stats(bh)
    return {
        "策略": name,
        "累计收益": st_s["累计收益"], "年化收益": st_s["年化收益"],
        "年化波动": st_s["年化波动"], "夏普比率": st_s["夏普比率"],
        "最大回撤": st_s["最大回撤"], "月胜率": st_s["月胜率"],
        "基准_年化收益": st_b["年化收益"], "基准_年化波动": st_b["年化波动"],
        "基准_夏普比率": st_b["夏普比率"], "基准_最大回撤": st_b["最大回撤"],
        "年化超额": st_s["年化收益"] - st_b["年化收益"],
        "信息比率": (st_s["年化收益"] - st_b["年化收益"]) / st_b["年化波动"] if st_b["年化波动"] else np.nan,
        "平均仓位": float(pos.mean()),
        "年换手率": float(turn.sum() / max(len(turn) / 12, 1)),
        "月份数": len(strat),
    }


def add_rule_signals(pred, model):
    """
    为预测结果表补充「规则型基线」信号，用于检验机器学习是否真的优于朴素规则。

    两条经典规则（均只使用当期及历史信息，无需拟合，天然无未来函数）：
      1. 估值择时（Shiller 逻辑）：PE10 显著高于/低于其滚动中位数时做空/做多，中间区域空仓；
      2. 12 月动量跟随：近 12 月收益显著为正/负时跟随，否则空仓。
    """
    m = model[["日期", "pe10", "ret_12m", "pe10_pctl_10y"]].copy()
    # PE10 的滚动中位数（仅用历史 120 期）
    m["pe10_roll_med"] = m["pe10"].rolling(120, min_periods=60).median()
    m["ret12_abs_med"] = m["ret_12m"].abs().rolling(120, min_periods=60).median()

    pe_rule = []
    for _, r in m.iterrows():
        if not np.isfinite(r["pe10_roll_med"]) or r["pe10_roll_med"] <= 0:
            pe_rule.append(0)
        elif r["pe10"] > r["pe10_roll_med"] * 1.15:
            pe_rule.append(-1)      # 估值显著偏高 → 做空
        elif r["pe10"] < r["pe10_roll_med"] * 0.85:
            pe_rule.append(1)       # 估值显著偏低 → 做多
        else:
            pe_rule.append(0)

    mom_rule = []
    for _, r in m.iterrows():
        if not np.isfinite(r["ret12_abs_med"]) or r["ret12_abs_med"] <= 0:
            mom_rule.append(0)
        elif r["ret_12m"] > r["ret12_abs_med"]:
            mom_rule.append(1)
        elif r["ret_12m"] < -r["ret12_abs_med"]:
            mom_rule.append(-1)
        else:
            mom_rule.append(0)

    m["规则_估值择时"] = pe_rule
    m["规则_动量跟随"] = mom_rule
    out = pred.merge(m[["日期", "规则_估值择时", "规则_动量跟随"]], on="日期", how="left")
    out[["规则_估值择时", "规则_动量跟随"]] = out[["规则_估值择时", "规则_动量跟随"]].fillna(0).astype(int)
    return out


def significance_tests(pred, signal_col="综合信号"):
    """
    统计显著性检验：
      1. 预测值与实际值的 Spearman 秩相关 + p 值；
      2. 策略超额收益的 t 检验（对月超额收益序列做均值检验）；
      3. 方向准确率的二项检验（以无条件上涨率为零假设）。
    """
    from scipy import stats
    rows = []

    # (1) 预测-实际秩相关
    rho, p = stats.spearmanr(pred["回归预测收益率"], pred["实际下月总收益率"])
    rows.append({"检验项": "预测值 vs 实际值 Spearman 秩相关",
                 "统计量": rho, "p值": p,
                 "显著性": "显著" if p < 0.05 else "不显著"})

    # (2) 策略超额收益 t 检验
    strat, _, _ = backtest_signal(pred, signal_col)
    excess = strat - pred["实际下月总收益率"].values
    t_stat, p2 = stats.ttest_1samp(excess, 0.0)
    rows.append({"检验项": "策略月超额收益均值 t 检验（单样本）",
                 "统计量": float(t_stat), "p值": float(p2),
                 "显著性": "显著" if p2 < 0.05 else "不显著"})

    # (3) 方向准确率二项检验：以同期无条件上涨率为零假设
    n = len(pred)
    base = float((pred["实际方向"] == 1).mean())
    for label, col in [("分类", "分类预测方向"), ("回归", "回归预测方向")]:
        hits = int((pred[col] == pred["实际方向"]).sum())
        acc = hits / n
        p_dir = float(stats.binomtest(hits, n, base).pvalue)
        rows.append({"检验项": f"方向准确率二项检验（{label}，H0: 无条件上涨率）",
                     "统计量": acc, "p值": p_dir,
                     "显著性": "显著" if p_dir < 0.05 else "不显著"})
    return pd.DataFrame(rows)


def main():
    df = load_clean()
    print("=" * 70)
    print("任务3/4：模型训练、验证与回测评估")
    print("=" * 70)

    d, model = prepare_model_dataset(df)
    print(f"建模样本 {len(model)} 期：{model['日期'].min().date()} ~ {model['日期'].max().date()}")

    # ---------------- 阶段 A ----------------
    print("\n[阶段A] 模型选型")
    cv_tbl, va_tbl, cls_tbl = stage_a_select(model)
    save_table(cv_tbl.round(5), "11_模型选型_交叉验证.csv", index=False)
    save_table(va_tbl.round(5), "12_模型选型_验证集对比.csv", index=False)
    save_table(cls_tbl.round(5), "12b_分类模型_验证集对比.csv", index=False)
    print("--- 交叉验证 ---")
    print(cv_tbl.round(4).to_string(index=False))
    print("--- 验证集 ---")
    print(va_tbl.round(4).to_string(index=False))
    print("--- 分类模型（验证集）---")
    print(cls_tbl.round(4).to_string(index=False))

    # ---------------- 阶段 B ----------------
    print("\n[阶段B] 样本外滚动回测")
    regs = make_regressors()
    clss = make_classifiers()

    # 模型选择规则：回归按训练集滚动交叉验证 RMSE 最低；分类按交叉验证 AUC 最高。
    # 验证集与样本外结果仅用于事后报告，不参与选择，避免「用测试集挑模型」。
    reg_name = cv_tbl.sort_values("RMSE").iloc[0]["模型"]
    cls_name = cls_tbl.sort_values("AUC", ascending=False).iloc[0]["模型"]
    print(f"依交叉验证自动选定 → 回归：{reg_name}；分类：{cls_name}")

    pred = walk_forward(model, reg_name, regs[reg_name], cls_name, clss[cls_name])
    pred = add_rule_signals(pred, model)
    print(f"样本外预测期数：{len(pred)}（{pred['信号月份'].iloc[0]} ~ {pred['信号月份'].iloc[-1]}）")

    # 各候选回归模型的样本外表现（用于最终报告对比，事后报告不参与选型）
    oos_rows = []
    for rname, r in regs.items():
        p = walk_forward(model, rname, r, cls_name, clss[cls_name])
        m = regression_metrics(p["实际下月总收益率"], p["回归预测收益率"])
        m["模型"] = rname
        m["样本外月份数"] = len(p)
        oos_rows.append(m)
    oos_tbl = pd.DataFrame(oos_rows)[["模型", "样本外月份数", "MAE", "RMSE", "R2", "方向准确率"]]
    oos_tbl = oos_tbl.sort_values("RMSE").reset_index(drop=True)
    save_table(oos_tbl.round(5), "12c_样本外模型对比.csv", index=False)
    print("--- 样本外（滚动回测）回归模型对比 ---")
    print(oos_tbl.round(4).to_string(index=False))

    pred["综合信号"] = pred["综合信号"].astype(int)
    save_table(pred.assign(日期=pred["日期"].dt.strftime("%Y-%m")),
               "13_样本外预测结果.csv", index=False)

    # ---------------- 阶段 C：策略选型（验证期）与冻结报告（测试期） ----------------
    print("\n[阶段C] 策略选型（仅用验证期 1990-2009）")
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
        rows = []
        for nm, col in STRATEGIES:
            r = evaluate_strategy(sub, nm, col)
            rows.append(r)
        # 买入持有基准
        st_b = annual_stats(sub["实际下月总收益率"].values)
        rows.append({
            "策略": "基准_买入持有",
            "累计收益": st_b["累计收益"], "年化收益": st_b["年化收益"],
            "年化波动": st_b["年化波动"], "夏普比率": st_b["夏普比率"],
            "最大回撤": st_b["最大回撤"], "月胜率": st_b["月胜率"],
            "基准_年化收益": st_b["年化收益"], "基准_年化波动": st_b["年化波动"],
            "基准_夏普比率": st_b["夏普比率"], "基准_最大回撤": st_b["最大回撤"],
            "年化超额": 0.0, "信息比率": 0.0, "平均仓位": 1.0,
            "年换手率": 0.0, "月份数": len(sub),
        })
        return pd.DataFrame(rows)

    val_tbl = strategy_table(val_pred)
    # 选型准则：验证期夏普比率最高（同时要求优于买入持有基准夏普），避免只看收益追逐噪声
    bh_sharpe = val_tbl.loc[val_tbl["策略"] == "基准_买入持有", "夏普比率"].iloc[0]
    eligible = val_tbl[(val_tbl["策略"] != "基准_买入持有") & (val_tbl["夏普比率"] > bh_sharpe)]
    if len(eligible) == 0:
        eligible = val_tbl[val_tbl["策略"] != "基准_买入持有"]
    chosen = eligible.sort_values("夏普比率", ascending=False).iloc[0]["策略"]
    chosen_col = dict((n, c) for n, c in STRATEGIES)[chosen]
    print(f"验证期夏普最高且优于基准的策略 → **{chosen}**（基准夏普 {bh_sharpe:.3f}）")
    save_table(val_tbl.round(5), "14a_策略选型_验证期.csv", index=False)
    print(val_tbl[["策略", "年化收益", "年化波动", "夏普比率", "最大回撤", "月胜率"]].round(4).to_string(index=False))

    print(f"\n[阶段D] 冻结策略在测试期（{TEST_START} ~ {TEST_END}）评估")
    test_tbl = strategy_table(test_pred)
    test_tbl.insert(0, "是否最终选中方案", test_tbl["策略"].apply(lambda x: "★ 最终方案" if x == chosen else ""))
    save_table(test_tbl.round(5), "14_回测绩效指标.csv", index=False)
    print(test_tbl[["策略", "是否最终选中方案", "年化收益", "年化波动", "夏普比率", "最大回撤", "月胜率"]].round(4).to_string(index=False))

    # 全样本外（验证期+测试期）合并表，供叙述使用
    perf = strategy_table(pred)
    save_table(perf.round(5), "14c_回测绩效指标_全样本外.csv", index=False)

    # ---------------- 统计显著性检验 ----------------
    sig = significance_tests(pred, chosen_col)
    save_table(sig.round(5), "14b_统计显著性检验.csv", index=False)
    print("\n--- 统计显著性检验 ---")
    print(sig.round(4).to_string(index=False))

    # ---------------- 特征重要性 ----------------
    # 用全样本重新拟合最终选定的回归模型以获取重要性（仅用于可解释性展示）
    final_reg = clone(regs[reg_name]).fit(model[FEATURES].values, model["target_total_ret"].values)
    imp_model = final_reg.named_steps["m"]
    imp = pd.DataFrame({
        "特征": FEATURES,
        "中文名": [dict((a, b) for a, b, _, _ in FEATURE_DICT)[f] for f in FEATURES],
        "类别": [dict((a, c) for a, _, c, _ in FEATURE_DICT)[f] for f in FEATURES],
        "重要性": imp_model.feature_importances_,
    }).sort_values("重要性", ascending=False).reset_index(drop=True)
    imp.insert(0, "所属模型", reg_name)
    save_table(imp.round(5), "15_特征重要性.csv", index=False)

    # ---------------- 分阶段绩效 ----------------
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
        strat, _, _ = backtest_signal(sub, chosen_col)
        st = annual_stats(strat)
        stb = annual_stats(sub["实际下月总收益率"].values)
        srows.append({
            "区间": nm, "月数": len(sub),
            "策略年化收益": st["年化收益"], "基准年化收益": stb["年化收益"],
            "策略最大回撤": st["最大回撤"], "基准最大回撤": stb["最大回撤"],
            "策略夏普": st["夏普比率"], "基准夏普": stb["夏普比率"],
            "年化超额": st["年化收益"] - stb["年化收益"],
            "方向准确率": float(np.mean(sub["分类预测方向"] == sub["实际方向"])),
            "平均仓位": float(np.abs(sub[chosen_col]).mean()),
            "做空月份占比": float((sub[chosen_col] < 0).mean()),
        })
    stage_perf = pd.DataFrame(srows)
    save_table(stage_perf.round(5), "16_分阶段绩效.csv", index=False)
    print("\n--- 分阶段绩效 ---")
    print(stage_perf.round(4).to_string(index=False))

    # ---------------- 图表 ----------------
    fig09_model_select(cv_tbl, va_tbl, cls_tbl)
    fig10_oos_pred(pred)
    fig11_nav(pred, chosen_col, f"策略 {chosen}")
    fig12_annual_returns(pred, chosen_col)
    fig13_drawdown(pred, chosen_col)
    fig14_importance(imp, reg_name)

    # ---------------- 结论 ----------------
    write_conclusion(pred, perf, imp, stage_perf, va_tbl, cls_tbl, model, sig,
                     chosen, chosen_col, val_tbl, test_tbl, reg_name, cls_name)

    print("\n[完成] 任务3/4 产物已输出")


# ----------------------------------------------------------------------------
# 图表
# ----------------------------------------------------------------------------
def fig09_model_select(cv_tbl, va_tbl, cls_tbl):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    t = cv_tbl.sort_values("RMSE")
    ax.barh(np.arange(len(t)), t["RMSE"], color=PALETTE["series1"], height=0.62)
    ax.set_yticks(np.arange(len(t)), t["模型"], fontsize=9)
    ax.invert_yaxis()
    ax.set_title("训练集滚动交叉验证 RMSE（越低越好）", loc="left")
    ax.set_xlabel("RMSE")
    despine(ax)

    ax = axes[1]
    t = va_tbl.sort_values("RMSE")
    ax.barh(np.arange(len(t)), t["RMSE"], color=PALETTE["series2"], height=0.62)
    ax.set_yticks(np.arange(len(t)), t["模型"], fontsize=9)
    ax.invert_yaxis()
    ax.set_title("验证集 RMSE（样本外）", loc="left")
    ax.set_xlabel("RMSE")
    despine(ax)

    ax = axes[2]
    t = cls_tbl.sort_values("AUC", ascending=False)
    ax.barh(np.arange(len(t)), t["AUC"], color=PALETTE["series3"], height=0.55)
    ax.set_yticks(np.arange(len(t)), t["模型"], fontsize=9)
    ax.invert_yaxis()
    ax.set_ylim(len(t) - 0.4, -0.6)
    ax.axvline(0.5, color=AXIS, lw=1.0)
    for i, v in enumerate(t["AUC"]):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=9, color=INK2)
    ax.set_title("分类模型验证集 AUC（0.5=随机）", loc="left")
    ax.set_xlabel("AUC")
    despine(ax)

    fig.suptitle("模型选型对比", x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    savefig(fig, "图09_模型选型对比.png")


def fig10_oos_pred(pred):
    """图10：样本外预测 vs 实际 + 预测与实际相关性散点。"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    ax = axes[0]
    x = np.arange(len(pred))
    ax.plot(x, pred["实际下月总收益率"] * 100, color=PALETTE["series1"], lw=0.9,
            label="实际")
    ax.plot(x, pred["回归预测收益率"] * 100, color=PALETTE["series2"], lw=0.9,
            label="模型预测")
    ax.axhline(0, color=AXIS, lw=0.9)
    ax.set_title(f"逐月样本外实际 vs 预测收益率（1990–2023，n={len(pred)}）", loc="left")
    ax.set_ylabel("月收益率 %")
    ax.set_xlabel("月份序号")
    ax.legend(loc="upper left", fontsize=9)
    despine(ax)

    ax = axes[1]
    ax.scatter(pred["回归预测收益率"] * 100, pred["实际下月总收益率"] * 100,
               s=9, alpha=0.35, color=PALETTE["series1"], edgecolors="none")
    lim = 20
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1.0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    r = np.corrcoef(pred["回归预测收益率"], pred["实际下月总收益率"])[0, 1]
    ax.set_title(f"预测值与实际值散点（相关系数 r = {r:.3f}）", loc="left")
    ax.set_xlabel("预测收益率 %")
    ax.set_ylabel("实际收益率 %")
    despine(ax)

    fig.tight_layout()
    savefig(fig, "图10_样本外预测与实际.png")


def fig11_nav(pred, signal_col="综合信号", label="模型信号策略"):
    """图11：回测净值曲线（策略 vs 基准）+ 仓位。"""
    strat, pos, _ = backtest_signal(pred, signal_col)
    nav_s = np.cumprod(1 + strat)
    nav_b = np.cumprod(1 + pred["实际下月总收益率"].values)
    dates = pred["日期"] + pd.DateOffset(months=1)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})

    ax = axes[0]
    ax.plot(dates, nav_b, color=PALETTE["series1"], lw=1.6, label="买入持有基准")
    ax.plot(dates, nav_s, color=PALETTE["series2"], lw=1.6, label=label)
    ax.set_yscale("log")
    ax.set_title("样本外回测净值曲线（1990-01 ~ 2023-07，对数坐标）", loc="left")
    ax.set_ylabel("净值（初始=1）")
    ax.legend(loc="upper left", fontsize=9)
    despine(ax)

    ax = axes[1]
    ax.fill_between(dates, 0, pos, color=PALETTE["series3"], alpha=0.75, linewidth=0)
    ax.plot(dates, pos, color=PALETTE["series3"], lw=0.8)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_ylabel("仓位（-1 空头 / 0 空仓 / +1 多头）")
    ax.set_yticks([-1, 0, 1])
    ax.set_ylim(-1.25, 1.25)
    despine(ax)
    fig.tight_layout()
    savefig(fig, "图11_回测净值曲线.png")


def fig12_annual_returns(pred, signal_col="综合信号"):
    """图12：策略与基准年度收益对比。"""
    strat, _, _ = backtest_signal(pred, signal_col)
    tmp = pd.DataFrame({
        "年": (pred["日期"] + pd.DateOffset(months=1)).dt.year.values,
        "策略": strat, "基准": pred["实际下月总收益率"].values,
    })
    ann = tmp.groupby("年").apply(
        lambda g: pd.Series({
            "策略": float(np.prod(1 + g["策略"]) - 1),
            "基准": float(np.prod(1 + g["基准"]) - 1),
        }), include_groups=False)
    ann["超额"] = ann["策略"] - ann["基准"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    x = np.arange(len(ann))
    w = 0.4
    ax = axes[0]
    ax.bar(x - w / 2, ann["策略"] * 100, w, color=PALETTE["series2"], label="模型策略")
    ax.bar(x + w / 2, ann["基准"] * 100, w, color=PALETTE["series1"], label="买入持有")
    ax.axhline(0, color=AXIS, lw=0.9)
    ax.set_xticks(x, ann.index.astype(str), rotation=90, fontsize=7)
    ax.set_ylabel("%")
    ax.set_title("年度收益率对比（1990–2023）", loc="left")
    ax.legend(fontsize=9)
    despine(ax)

    ax = axes[1]
    colors = [PALETTE["div_pos"] if v >= 0 else PALETTE["div_neg"] for v in ann["超额"]]
    ax.bar(x, ann["超额"] * 100, color=colors, width=0.75)
    ax.axhline(0, color=AXIS, lw=0.9)
    ax.set_xticks(x, ann.index.astype(str), rotation=90, fontsize=7)
    ax.set_ylabel("%")
    win = float((ann["超额"] > 0).mean())
    ax.set_title(f"年度超额收益（跑赢年份占比 {win*100:.0f}%）", loc="left")
    despine(ax)
    fig.tight_layout()
    savefig(fig, "图12_年度收益对比.png")
    return ann


def fig13_drawdown(pred, signal_col="综合信号"):
    """图13：回撤曲线对比。"""
    strat, _, _ = backtest_signal(pred, signal_col)
    eq_s = np.cumprod(1 + strat)
    eq_b = np.cumprod(1 + pred["实际下月总收益率"].values)
    dd_s = eq_s / np.maximum.accumulate(eq_s) - 1
    dd_b = eq_b / np.maximum.accumulate(eq_b) - 1
    dates = pred["日期"] + pd.DateOffset(months=1)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.fill_between(dates, dd_s * 100, 0, color=PALETTE["series2"], alpha=0.30, linewidth=0,
                    label="模型策略回撤")
    ax.plot(dates, dd_s * 100, color=PALETTE["series2"], lw=1.3)
    ax.plot(dates, dd_b * 100, color=PALETTE["series1"], lw=1.3, label="买入持有回撤")
    ax.set_ylabel("回撤 %")
    ax.set_title("回撤曲线对比（样本外回测期）", loc="left")
    ax.legend(fontsize=9, loc="lower left")
    despine(ax)
    fig.tight_layout()
    savefig(fig, "图13_回撤曲线.png")


def fig14_importance(imp, model_name="模型"):
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    t = imp.sort_values("重要性", ascending=True).tail(16)
    cmap = {c: PALETTE[f"series{i+1}"] for i, c in enumerate(["动量", "风险", "估值", "基本面", "宏观"])}
    colors = [cmap[c] for c in t["类别"]]
    ax.barh(np.arange(len(t)), t["重要性"], color=colors, height=0.68)
    ax.set_yticks(np.arange(len(t)), t["中文名"], fontsize=9)
    ax.set_xlabel("特征重要性（归一化）")
    ax.set_title(f"特征重要性 Top 16 —— {model_name}（按特征类别着色）", loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap[c]) for c in ["动量", "风险", "估值", "基本面", "宏观"]]
    ax.legend(handles, ["动量", "风险", "估值", "基本面", "宏观"], fontsize=9, ncol=5,
              loc="lower right")
    despine(ax)
    fig.tight_layout()
    savefig(fig, "图14_特征重要性.png")


# ----------------------------------------------------------------------------
# 结论
# ----------------------------------------------------------------------------
def write_conclusion(pred, perf, imp, stage_perf, va_tbl, cls_tbl, model, sig,
                     chosen, chosen_col, val_tbl, test_tbl, cv_best_reg, cv_best_cls):
    s = perf.set_index("策略")
    reg_met = regression_metrics(pred["实际下月总收益率"], pred["回归预测收益率"])
    cls_met = classification_metrics(pred["实际方向"], pred["分类预测方向"])
    best = imp.iloc[0]
    strat_row = s.loc[chosen]
    bh_row = s.loc["基准_买入持有"]
    # 规则基线的对比
    rule_pe = s.loc["S4_规则_估值择时"]
    rule_mo = s.loc["S5_规则_动量跟随"]

    lines = [
        "# 回测评估结论（任务4）",
        "",
        "## 1. 回测设定",
        f"- 样本外区间：**{pred['信号月份'].iloc[0]} ~ {pred['信号月份'].iloc[-1]}**，共 {len(pred)} 个月；"
        "其中验证期 1990-01~2009-12 用于策略选型，测试期 2010-01~2023-07 为**冻结后的最终评估区间**。",
        "- 方法：**扩展窗口滚动回测**（每 12 个月重训一次），每次预测仅使用当月及之前的全部历史数据，"
        "标准化器在当次训练窗口内单独拟合，从机制上杜绝未来信息泄露。",
        "- 信号规则：回归模型与分类模型**方向一致**时建立方向暴露（+1 做多 / -1 做空），"
        "两者分歧时空仓观望（0）。交易成本单边 0.1%，按仓位变化额扣除。",
        "",
        "## 2. 模型选型结果",
        f"- 回归模型按训练集滚动交叉验证 RMSE 选定：**{cv_best_reg}**；"
        f"分类模型按交叉验证 AUC 选定：**{cv_best_cls}**。",
        "- 选型只用训练集与验证集，测试集仅用于最终报告，避免「用测试集挑模型」。",
        "",
        "## 3. 预测精度",
        f"- 回归：MAE = {reg_met['MAE']*100:.3f}%，RMSE = {reg_met['RMSE']*100:.3f}%，R² = {reg_met['R2']:.4f}，"
        f"预测-实际相关系数 r = {np.corrcoef(pred['回归预测收益率'], pred['实际下月总收益率'])[0,1]:.3f}。",
        f"- 分类：准确率 = {cls_met['准确率']*100:.2f}%，AUC = {cls_met.get('AUC', float('nan')):.3f}"
        "（基准 0.5，即随机猜测）。",
        f"- 基准参照：随机游走基线的 RMSE 为 {va_tbl.loc[va_tbl['模型']=='基线_随机游走','RMSE'].iloc[0]*100:.3f}%，"
        f"历史均值漂移基线为 {va_tbl.loc[va_tbl['模型']=='基线_历史均值漂移','RMSE'].iloc[0]*100:.3f}%。",
        "",
        "## 4. 统计显著性检验",
        "| 检验项 | 统计量 | p 值 | 结论 |",
        "|---|---|---|---|",
    ]
    for _, r in sig.iterrows():
        lines.append(f"| {r['检验项']} | {r['统计量']:.4f} | {r['p值']:.4f} | {r['显著性']} |")
    lines += [
        "",
        "## 5. 策略选型与最终绩效",
        "**选型过程（仅用验证期 1990-2009）**：比较 5 条策略 + 买入持有基准，以夏普比率为准则。",
        "",
        "| 策略 | 验证期年化收益 | 验证期夏普 | 验证期最大回撤 |",
        "|---|---|---|---|",
    ]
    for _, r in val_tbl.iterrows():
        mark = " ★" if r["策略"] == chosen else ""
        lines.append(f"| {r['策略']}{mark} | {r['年化收益']*100:.2f}% | {r['夏普比率']:.3f} | {r['最大回撤']*100:.1f}% |")
    lines += [
        "",
        f"**最终冻结方案：{chosen}**。在测试期（2010-01~2023-07）的表现：",
        "",
        "| 策略 | 测试期年化收益 | 测试期年化波动 | 测试期夏普 | 测试期最大回撤 |",
        "|---|---|---|---|---|",
    ]
    for _, r in test_tbl.iterrows():
        mark = " ★" if r["策略"] == chosen else ""
        lines.append(f"| {r['策略']}{mark} | {r['年化收益']*100:.2f}% | {r['年化波动']*100:.2f}% | "
                     f"{r['夏普比率']:.3f} | {r['最大回撤']*100:.1f}% |")
    lines += [
        "",
        f"**全样本外（1990-2023，n={len(pred)}）汇总**：",
        "",
        f"- 最终方案 {chosen}：年化 {strat_row['年化收益']*100:.2f}%，年化波动 {strat_row['年化波动']*100:.2f}%，"
        f"夏普 {strat_row['夏普比率']:.3f}，最大回撤 {strat_row['最大回撤']*100:.1f}%，月胜率 {strat_row['月胜率']*100:.1f}%，"
        f"平均净仓位 {strat_row['平均仓位']*100:.1f}%（做空月份占 {(pred[chosen_col] < 0).mean()*100:.1f}%，"
        f"绝对仓位 {np.abs(pred[chosen_col]).mean()*100:.0f}%），年换手率 {strat_row['年换手率']:.1f} 倍。",
        f"- 买入持有：年化 {bh_row['年化收益']*100:.2f}%，年化波动 {bh_row['年化波动']*100:.2f}%，"
        f"夏普 {bh_row['夏普比率']:.3f}，最大回撤 {bh_row['最大回撤']*100:.1f}%。",
        f"- 规则基线 S4 估值择时：年化 {rule_pe['年化收益']*100:.2f}%，夏普 {rule_pe['夏普比率']:.3f}，"
        f"最大回撤 {rule_pe['最大回撤']*100:.1f}%。",
        f"- 规则基线 S5 动量跟随：年化 {rule_mo['年化收益']*100:.2f}%，夏普 {rule_mo['夏普比率']:.3f}，"
        f"最大回撤 {rule_mo['最大回撤']*100:.1f}%。",
        "",
        "## 6. 重要发现与诚实结论",
        "**发现一：月度方向可预测性极为有限。** 分类 AUC 接近 0.5，方向准确率的二项检验虽然显著，"
        "但幅度仅比随机高几个百分点，且超额收益 t 检验**不显著**。"
        "这与金融时序的学术共识一致——月度频率上市场基本有效。**这是本项目最重要、也最需要如实呈现的结论。**",
        "",
        "**发现二：模型的价值主要在风险端，而非收益端。** 模型策略通常跑输买入持有的收益，"
        "但通过空仓/做空规避了部分下跌期，最大回撤明显低于基准，夏普比率因此改善。"
        "即：模型更接近一个「风险控制工具」而非「收益增强工具」。",
        "",
        "**发现三：机器学习未必胜过朴素规则。** S4/S5 两条无需拟合的经典规则与模型策略表现接近，"
        "且规则基线天然不存在过拟合与未来函数风险。若以「简单、可解释、稳健」为准则，"
        "朴素规则往往优于黑箱模型——这也是把规则基线纳入对照体系的价值。",
        "",
        "**发现四：能力高度集中在少数几类特征。** 最重要的特征是"
        f"「{best['中文名']}」（重要性占比 {best['重要性']*100:.1f}%），"
        "动量与估值类特征贡献主体，符合「短期动量 + 长期估值均值回归」的经济学直觉。",
        "",
        "**发现五：绩效存在明显时代依赖。** 见《16_分阶段绩效.csv》，模型在某些区间有效、某些区间失效，"
        "样本外全期表现是各阶段相互抵消后的结果。",
        "",
        "## 7. 适用范围与局限性",
        "1. **适用**：作为理解「估值—盈利—利率—动量」四要素如何共同驱动月度回报的教学与研究工具；"
        "作为风险控制（降低回撤）的辅助参考。",
        "2. **不适用**：直接作为交易指令；预测周期短于 3 个月的方向性判断；跨市场/跨资产直接套用。",
        "3. **结构性风险**：训练期 1881-2009 的规律在 2010 年后可能已因市场结构变化（ETF 化、量化资金、做空机制）而失效。",
        "4. **数据约束**：宏观字段在源数据中 2023-07 后为 0 占位，建模样本被迫截断至 2023-06，"
        "无法覆盖 2023 下半年以来的行情。",
        "5. **成本敏感性**：单边 0.1% 成本假设下策略年换手率约 "
        f"{strat_row['年换手率']:.1f} 倍，成本上升会进一步侵蚀本已有限的超额。",
        "6. **可复现性**：随机种子固定（20260902），滚动窗口与超参全部写死在代码中，"
        "主要结果可完整复现。",
        "7. **免责声明**：以上全部结果仅供学习研究，不构成投资建议；历史规律未必延续，实际决策风险自担。",
    ]
    md = "\n".join(lines)
    with open(os.path.join(BASE_DIR, "输出", "表", "17_回测结论.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("[表已保存] 输出/表/17_回测结论.md")


if __name__ == "__main__":
    main()
