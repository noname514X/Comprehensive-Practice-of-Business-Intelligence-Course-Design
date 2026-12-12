# -*- coding: utf-8 -*-
"""交付物一致性体检：核对 报告.md / 汇报.pptx / 演讲稿.md 与 results/*.csv、原始数据。

用法：.venv/bin/python analysis/src/check_consistency.py
"""
from __future__ import annotations

import re
import statistics
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "analysis" / "results"
REPORT = ROOT / "analysis" / "报告.md"
SPEECH = ROOT / "analysis" / "演讲稿.md"
PPTX = ROOT / "outputs" / "汇报.pptx"

ok, bad = 0, 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global ok, bad
    if cond:
        ok += 1
        print(f"  OK   {label}")
    else:
        bad += 1
        print(f"  FAIL {label}   {detail}")


def approx(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def main() -> int:
    report = REPORT.read_text(encoding="utf-8")
    speech = SPEECH.read_text(encoding="utf-8")
    prs = Presentation(PPTX)
    ppt_text = []
    for s in prs.slides:
        buf = []
        for sh in s.shapes:
            if sh.has_text_frame:
                buf.append(sh.text_frame.text)
            if sh.has_table:
                for r in sh.table.rows:
                    buf.append(" | ".join(c.text for c in r.cells))
        ppt_text.append("\n".join(buf))
    ppt_all = "\n".join(ppt_text)

    # ---------------------------------------------------------- 1. 回测指标
    print("\n[1] 回测指标（backtest_metrics_final.csv → 报告 §5.2 / PPT p07）")
    bt = pd.read_csv(RES / "backtest_metrics_final.csv", encoding="utf-8-sig")
    for _, r in bt.iterrows():
        cut = r["cut"]
        row = re.search(rf"^\| {re.escape(cut)} \|(.+)$", report, re.M)
        check(f"报告含切点 {cut}", row is not None)
        if row:
            cells = [c.strip().replace("*", "") for c in row.group(1).split("|")]
            check(f"  {cut} 清洗后 MAPE",
                  f"{r['MAPE_clean']:.2f}%" in cells,
                  f"CSV={r['MAPE_clean']:.2f}% 报告={cells}")
            check(f"  {cut} 清洗后 MAE",
                  f"{r['MAE_clean']:.0f}" in cells,
                  f"CSV={r['MAE_clean']:.0f} 报告={cells}")
            check(f"  {cut} 清洗后 RMSE",
                  f"{r['RMSE_clean']:.0f}" in cells,
                  f"CSV={r['RMSE_clean']:.0f} 报告={cells}")
        check(f"  {cut} 出现在 PPT p07", cut in ppt_text[6], "")

    mae = statistics.mean([float(r.MAPE_clean) for r in bt.itertuples()])  # noqa: F841
    rmse = statistics.mean([float(r.RMSE_clean) for r in bt.itertuples()])  # noqa: F841
    r2 = statistics.mean([float(r.R2_clean) for r in bt.itertuples()])  # noqa: F841
    check("报告均值 MAPE 3.303%", "3.303%" in report, "")
    check("报告均值 MAE 7369", "7369" in report, "")
    check("报告均值 RMSE 9171", "9171" in report, "")
    check("报告均值 R² 0.869", "0.869" in report, "")
    check("PPT p07 均值 MAPE 3.30%", "3.30%" in ppt_text[6], "")
    check("PPT p07 均值 R² 0.869", "0.869" in ppt_text[6], "")
    check("演讲稿 MAPE 3.30%", "3.30%" in speech, "")
    check("演讲稿 R² 0.869", "0.869" in speech, "")
    check("停机点命中率 100%", all(float(r.hit0) == 100 for r in bt.itertuples()), "")

    # ---------------------------------------------------------- 2. 基准对比
    print("\n[2] 基准模型对比（benchmark_models.csv → 报告 §5.3 / PPT p08）")
    bm = pd.read_csv(RES / "benchmark_models.csv", encoding="utf-8-sig")
    for _, r in bm.iterrows():
        name = str(r["模型"])
        short = re.sub(r"\s+", "", name.split("（")[0])
        check(f"报告含基准 {short}", short in re.sub(r"\s+", "", report), "")
        check(f"  {short} MAPE {r['MAPE']:.2f}%",
              f"{r['MAPE']:.2f}%" in report or f"{r['MAPE']:.4f}%" in report, "")
        check(f"  {short} RMSE {r['RMSE']:.0f}", f"{r['RMSE']:.0f}" in report, "")
        check(f"  {short} 在 PPT p08", short in re.sub(r"\s+", "", ppt_text[7]), "")
    check("报告 1.47%", "1.47%" in report, "")
    check("PPT p08 1.47%", "1.47%" in ppt_text[7], "")
    check("演讲稿 1.47%", "1.47%" in speech, "")

    # ---------------------------------------------------------- 3. 消融
    print("\n[3] 特征消融（ablation_features.csv → 报告 §3.4 / PPT p06）")
    ab = pd.read_csv(RES / "ablation_features.csv", encoding="utf-8-sig")
    for _, r in ab.iterrows():
        cfg = str(r["配置"])
        check(f"报告含消融配置 {cfg}",
              re.search(rf"\|\s*\*?\*?{re.escape(cfg)}\*?\*?\s*\|", report) is not None, "")
        check(f"  {cfg} MAPE {r['MAPE均值']:.3f}%",
              f"{r['MAPE均值']:.3f}%" in report, "")
    check("报告不含 cny/covid 于最终特征集",
          "不含 cny" in report and "不含 covid" in report, "")
    check("PPT p06 3.303%", "3.303%" in ppt_text[5], "")
    check("PPT p06 3.776%", "3.776%" in ppt_text[5], "")
    check("PPT p06 3.987%", "3.987%" in ppt_text[5], "")

    # ---------------------------------------------------------- 4. 日极值
    print("\n[4] 日极值（daily_extremes.csv → 报告 §6.2 / PPT p10）")
    de = pd.read_csv(RES / "daily_extremes.csv")
    for _, r in de.iterrows():
        md = r["date"][5:].replace("-", "-")
        mm, dd = int(r["date"][5:7]), int(r["date"][8:10])
        check(f"报告含极值行 {r['date']}",
              f"{round(r['series_max']):,}" in report, "")
    check("报告 日最大 282,167", "282,167" in report, "")
    check("报告 日最小 192,583", "192,583" in report, "")
    check("PPT p10 10 行", sum(1 for l in ppt_text[9].split("\n")
                               if re.match(r"^\d{2}-\d{2} \|", l)) == 10, "")
    check("报告极值时刻 11:00 全部一致",
          all(r.series_max_time.endswith("11:00") for r in de.itertuples()), "")

    # ---------------------------------------------------------- 5. 预测文件
    print("\n[5] 10 天预测（forecast_10d.csv → 报告 §6.1 / PPT p09）")
    fc = pd.read_csv(RES / "forecast_10d.csv")
    check("forecast 960 行", len(fc) == 960, str(len(fc)))
    check("forecast 17 列", len(fc.columns) == 17, str(len(fc.columns)))
    check("报告 960 行 × 17 列", "960 行 × 17 列" in report, "")
    n_full = int((fc["maint"] == 0).sum())
    n_half = int((fc["maint"] == 0.51).sum())
    check("报告 4 全开 / 6 半开", f"{n_full} 个全开" in report and f"{n_half} 个半开" in report,
          f"CSV={n_full}/{n_half}")
    check("PPT p09 4 全开 6 半开",
          "4 个全开" in ppt_text[8] and "6 个半开" in ppt_text[8], "")
    check("预测时间范围正确",
          fc["ts"].iloc[0].startswith("2021-09-01") and fc["ts"].iloc[-1].startswith("2021-09-10"), "")
    check("预测无 NaN（关键列）",
          fc[["ts", "y_pred", "level_pred", "shape", "maint"]].isna().sum().sum() == 0, "")

    # ---------------------------------------------------------- 6. 原始数据
    print("\n[6] 原始数据（数据/train, 数据/test → 报告 §1.1）")
    specs = [("数据/train/附件1-区域15分钟负荷数据.csv", 128156),
             ("数据/train/附件2-气象数据.csv", 1345),
             ("数据/test/附件1-区域15分钟负荷预测数据.csv", 960),
             ("数据/test/附件2-预测时间段内的气象数据.csv", 91)]
    for path, n in specs:
        df = pd.read_csv(ROOT / path, encoding="gbk")
        check(f"{path.split('/')[-1]} 行数 {n}", len(df) == n, str(len(df)))
        check(f"  报告含 {n:,}", f"{n:,}" in report, "")
    for path, n in [("数据/train/附件3：工单_train.txt", 3077),
                    ("数据/test/附件3：工单_test.txt", 10)]:
        lines = [l for l in (ROOT / path).read_text(encoding="gbk").splitlines() if l.strip()]
        check(f"{path.split('/')[-1]} 行数 {n}", len(lines) == n, str(len(lines)))
        check(f"  报告含 {n:,}", f"{n:,}" in report, "")

    # ---------------------------------------------------------- 7. 交叉口径
    print("\n[7] 跨文档口径一致性")
    for doc, name in [(report, "报告"), (ppt_all, "PPT"), (speech, "演讲稿")]:
        check(f"{name} 未误称 2021-07-31 为休息日误判主因",
              not re.search(r"2021-07-31 切点.{0,40}休息日误判", doc), "")
        check(f"{name} 未误称 8 月 4~7 日大量骤降点",
              "8 月 4~7 日出现大量孤立骤降点" not in doc, "")
        check(f"{name} 未误用 8.6%", "8.6%" not in doc, "")
        check(f"{name} 未误用 93.6%", "93.6%" not in doc, "")
    check("报告 气象 5 个日期重复", "5 个日期存在重复行" in report, "")
    check("PPT p03 气象 5 个日期重复", "5 个日期重复" in ppt_text[2], "")
    check("报告 工单 8 种写法", "8 种写法" in report, "")
    check("PPT p03 工单 8 种写法", "8 种写法" in ppt_text[2], "")
    check("报告 周末 1.15 万/2.02 万", "1.15 万" in report and "2.02 万" in report, "")
    check("PPT p09 周末 1.2 万/2.0 万", "1.2 万" in ppt_text[8] and "2.0 万" in ppt_text[8], "")
    check("报告 4 月 30 切点为休息日失效案例", "2021-04-30 切点" in report, "")
    check("PPT p11 4 月 30 切点", "2021-04-30" in ppt_text[10], "")
    check("演讲稿 4 月 30 切点", "4 月 30 号切点" in speech, "")

    # ---------------------------------------------------------- 8. 页码对齐
    print("\n[8] PPT 页数 ↔ 演讲稿页码标注")
    n_slides = len(prs.slides)
    pages = [int(x) for x in re.findall(r"【PPT 第 (\d+) 页】", speech)]
    check(f"演讲稿标注页码连续 1~{n_slides}", pages == list(range(1, n_slides + 1)),
          str(pages))
    check(f"PPT 实际 {n_slides} 页", n_slides == 12, str(n_slides))
    check("演讲稿 1.47% 与 3.30% 同时出现且已区分",
          "1.47%" in speech and "3.30%" in speech and "两个窗口" in speech, "")

    # ---------------------------------------------------------- 9. 误差结构
    print("\n[9] 误差结构（报告 §5.4）")
    p = pd.read_csv(RES / "backtest_predictions_final.csv",
                    parse_dates=["ts", "date"]).drop_duplicates("ts", keep="last")
    p["maint"] = p["maint_x"]
    p["y"] = p["y_true"]
    sys.path.insert(0, str(ROOT / "analysis" / "src"))
    import features as F  # noqa: E402
    p = F.clean_outliers(p)
    p = p[(p["is_anomaly"] == 0) & (p["y_true"] > 0)].copy()
    p["ape"] = (p["y_pred"] - p["y_true"]).abs() / p["y_true"] * 100
    byh = p.groupby(p["ts"].dt.hour)["ape"].mean()
    check("报告称傍晚 17~21 点最高", byh.loc[17:21].mean() > byh.loc[0:6].mean(),
          f"傍晚={byh.loc[17:21].mean():.2f} 凌晨={byh.loc[0:6].mean():.2f}")
    check("PPT p08 傍晚 17~21 最高", "17~21" in ppt_text[7], "")
    check("演讲稿 傍晚 17~21 最高", "17~21" in speech, "")
    lo = p[p["y_true"] <= 150000]["ape"].median()
    hi = p[p["y_true"] > 280000]["ape"].median()
    check("报告 低负荷段相对误差更大", lo > hi, f"谷底={lo:.2f}% 峰段={hi:.2f}%")

    print(f"\n>>> 通过 {ok} 项，失败 {bad} 项")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
