# -*- coding: utf-8 -*-
"""把 analysis/报告.md 转成 analysis/报告.pdf（pandoc + xelatex）。

用法：.venv/bin/python analysis/src/make_report_pdf.py
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MD = ROOT / "analysis" / "报告.md"
OUT = ROOT / "analysis" / "报告.pdf"
BUILD = ROOT / "analysis" / "build" / "report"
FIG = ROOT / "analysis" / "figures"

PANDOC = shutil.which("pandoc")
XELATEX = shutil.which("xelatex")


def pick_font(candidates: list[str]) -> str | None:
    """挑一个系统里真实存在的中文字体（供 xeCJK 使用）。"""
    out = subprocess.run(["fc-list", ":lang=zh", "family"],
                         capture_output=True, text=True).stdout
    for c in candidates:
        # fc-list 的 family 列表里可能含多个名字，用逗号切开后精确比对
        for line in out.splitlines():
            names = [n.strip() for n in line.split(",")]
            if c in names:
                return c
    return None


def pick_mono(candidates: list[str]) -> str | None:
    """挑一个等宽字体（fc-list 不过滤 :lang=zh）。"""
    out = subprocess.run(["fc-list", "family"],
                         capture_output=True, text=True).stdout
    for c in candidates:
        for line in out.splitlines():
            names = [n.strip() for n in line.split(",")]
            if c in names:
                return c
    return None


def strip_manual_toc(md: str) -> str:
    """去掉 md 里手写的「## 目录」块，交给 pandoc 自动生成带页码的目录。"""
    lines = md.split("\n")
    out, i, removed = [], 0, False
    while i < len(lines):
        ln = lines[i]
        if re.match(r"^##\s+目录\s*$", ln):
            removed = True
            i += 1
            # 跳过到下一个二级标题
            while i < len(lines) and not re.match(r"^##\s+\S", lines[i]):
                i += 1
            continue
        if removed and re.match(r"^---\s*$", ln):
            i += 1
            continue
        out.append(ln)
        i += 1
    return "\n".join(out)


def main() -> int:
    if not (PANDOC and XELATEX):
        print("缺少 pandoc 或 xelatex")
        return 1

    BUILD.mkdir(parents=True, exist_ok=True)

    # 让报告中的图片能被打包器找到：md 里写的是 figures/xxx.png，
    # pandoc 以 md 所在目录为基准解析，故需建出 figures/ 子目录
    fig_sub = BUILD / "figures"
    fig_sub.mkdir(parents=True, exist_ok=True)
    for png in FIG.glob("*.png"):
        shutil.copy(png, fig_sub / png.name)

    main_font = pick_font(["Songti SC", "STSong", "PingFang SC", "Heiti SC"]) or "Songti SC"
    head_font = pick_font(["Heiti SC", "PingFang SC", "Songti SC"]) or main_font
    mono_font = pick_mono(["Menlo", "SF Mono", "Courier New", "Andale Mono"]) or "Menlo"
    # 等宽环境里的中文也要能显示：CJKmono 指向中文字体
    cjk_mono = pick_font(["Songti SC", "PingFang SC", "Heiti SC"]) or main_font
    print(f"字体: 正文={main_font} 标题={head_font} 等宽={mono_font} CJK等宽={cjk_mono}")

    # md 里已有手写编号，交给 pandoc 不要再加一层编号
    md_text = strip_manual_toc(MD.read_text(encoding="utf-8"))
    tmp_md = BUILD / "报告_for_pdf.md"
    tmp_md.write_text(md_text, encoding="utf-8")

    variables = [
        "-V", "documentclass=ctexart",
        "-V", f"CJKmainfont={main_font}",
        "-V", f"CJKsansfont={head_font}",
        "-V", f"CJKmonofont={cjk_mono}",
        "-V", f"monofont={mono_font}",
        "-V", "geometry:margin=2.4cm",
        "-V", "fontsize=11pt",
        "-V", "colorlinks=true",
        "-V", "linkcolor=blue!45!black",
        "-V", "urlcolor=blue!45!black",
        "-V", "toc-depth=2",
        "-V", "header-includes=\\usepackage{float}\\usepackage{booktabs}\\usepackage{longtable}\\usepackage{array}\\usepackage{multirow}\\usepackage{amssymb}",
        "-V", "include-before-body=\\renewcommand{\\contentsname}{目录}\\setcounter{tocdepth}{2}",
    ]
    filters = ["--toc", "--toc-depth=2",
               "--highlight-style=tango", "-f", "markdown+pipe_tables+raw_html"]

    cmd = [PANDOC, str(tmp_md), "-o", str(OUT),
           "--pdf-engine=xelatex", "--resource-path", f"{BUILD}:{FIG}",
           *variables, *filters]
    print("运行:", " ".join(cmd[:6]), "...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("pandoc 失败:\n", r.stdout[-3000:], "\n", r.stderr[-3000:])
        return 1

    # 校验产物
    try:
        import pymupdf
        d = pymupdf.open(OUT)
        txt = "".join(p.get_text() for p in d)
        print(f"已生成: {OUT}  ({len(d)} 页, {OUT.stat().st_size/1024:.0f} KB)")
        for probe in ["中短期电力资源负荷预测", "3.303%", "0.869", "1.47%",
                      "2021-09-01", "rest_ratio"]:
            print(f"  {'OK ' if probe in txt else 'MISS'} 含 {probe!r}")
        # 字体嵌入检查
        fonts = set()
        for p in d:
            for f in p.get_fonts():
                fonts.add((f[3], f[4]))
        print("  嵌入字体:", sorted({f[0] for f in fonts})[:8])
    except ImportError:
        print("已生成:", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
