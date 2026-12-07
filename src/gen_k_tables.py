"""由 输出/表/*选K指标.csv 生成 report.tex 中的两张选 K 评估表。

用法：
    python src/gen_k_tables.py            # 打印 LaTeX 片段
    python src/gen_k_tables.py --write    # 直接回写 src/report.tex

设计意图：报告中的选 K 指标表**不手抄**，而是直接从产物 CSV 读取，
避免文档与代码结果出现漂移（历史上出现过旧一轮数值残留）。
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "输出" / "表"
TEX = ROOT / "src" / "report.tex"

BEGIN_PH = "% >>> AUTO:K指标_投保人 >>>"
END_PH = "% <<< AUTO:K指标_投保人 <<<"
BEGIN_PV = "% >>> AUTO:K指标_机构 >>>"
END_PV = "% <<< AUTO:K指标_机构 <<<"


def read_k_csv(fname):
    with open(TAB / fname, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def fmt_table(rows, best_k, caption):
    """生成 tabular 块。

    加粗规则：选定的 K 加粗；各指标列的最优值加粗（轮廓/CH/综合评分取最大，
    DB 指数取最小）。所有数值均来自产物 CSV，不做任何手工换算。

    注意：表头与 caption 全部使用**纯文本**，不使用 LaTeX 行内数学——
    pandoc 的 LaTeX 读取器会把行内数学转成 OMML，在非 Word 阅读器中
    会被读成空白；正文中的 K、σ、→ 等符号同理，一律改为 Unicode。

    本函数生成的是**完整表格**（含 table 环境），调用方只需把
    report.tex 中原有的整块表格替换为 AUTO 标记块即可。
    """
    def best_of(col, smaller=False):
        vals = [float(r[col]) for r in rows]
        return min(vals) if smaller else max(vals)

    b_sil = best_of("轮廓系数")
    b_ch = best_of("CH指数")
    b_db = best_of("DB指数", smaller=True)
    b_score = best_of("综合评分")

    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{@{}rrrrrrr@{}}")
    lines.append(r"\toprule")
    lines.append(
        r"K & 轮廓系数 & CH 指数 & DB 指数 & 最小簇规模 & 簇规模 & 综合评分 \\")
    lines.append(r"\midrule")
    for r in rows:
        k = int(r["K"])
        sil = float(r["轮廓系数"])
        ch = float(r["CH指数"])
        db = float(r["DB指数"])
        score = float(r["综合评分"])
        cells = [
            rf"\textbf{{{k}}}" if k == best_k else str(k),
            rf"\textbf{{{sil:.4f}}}" if abs(sil - b_sil) < 1e-12 else f"{sil:.4f}",
            rf"\textbf{{{ch:.2f}}}" if abs(ch - b_ch) < 1e-9 else f"{ch:.2f}",
            rf"\textbf{{{db:.4f}}}" if abs(db - b_db) < 1e-12 else f"{db:.4f}",
            r["最小簇规模"],
            r["簇规模"].replace("/", "-"),
            rf"\textbf{{{score:.4f}}}" if abs(score - b_score) < 1e-12 else f"{score:.4f}",
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def build_all():
    ph = read_k_csv("投保人选K指标.csv")
    pv = read_k_csv("机构选K指标.csv")
    best_ph = max(ph, key=lambda r: float(r["综合评分"]))["K"]
    best_pv = max(pv, key=lambda r: float(r["综合评分"]))["K"]
    return (
        fmt_table(ph, int(best_ph), "投保人聚类评估指标（K 取 2 至 8）"),
        fmt_table(pv, int(best_pv), "机构聚类评估指标（K 取 2 至 8）"),
        int(best_ph),
        int(best_pv),
    )


def main():
    ph_block, pv_block, best_ph, best_pv = build_all()
    if "--write" in sys.argv:
        s = TEX.read_text(encoding="utf-8")
        for begin, end, block in (
            (BEGIN_PH, END_PH, ph_block),
            (BEGIN_PV, END_PV, pv_block),
        ):
            pat = re.compile(
                re.escape(begin) + r".*?" + re.escape(end), re.S)
            if not pat.search(s):
                raise SystemExit(f"未找到标记块: {begin}")
            # 用 lambda 避免替换串中的 \ 被当作正则转义
            s = pat.sub(lambda _m: begin + "\n" + block + "\n" + end, s)
        TEX.write_text(s, encoding="utf-8")
        print(f"已回写 {TEX}（最优 K：投保人 {best_ph}，机构 {best_pv}）")
    else:
        print(ph_block)
        print()
        print(pv_block)


if __name__ == "__main__":
    main()
