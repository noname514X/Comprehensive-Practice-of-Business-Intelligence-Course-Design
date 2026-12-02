# -*- coding: utf-8 -*-
"""
run_all.py
一键复现全流程：清洗 → 标签 → 画像 → 推荐 → Notebook → 文档。

用法：
    python3 code/run_all.py              # 仅重跑四个分析阶段
    python3 code/run_all.py --docs       # 分析阶段 + 重新生成文档（需 pandoc/xelatex）
    python3 code/run_all.py --docs-only  # 仅重建文档

依赖：
    pandas, numpy, scipy, matplotlib, seaborn, Pillow
    （文档环节另需 pandoc、xelatex、python-docx、python-pptx）

所有随机种子固定为 42，全部分析在本地完成，数据不出本机。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE, DOC_DIR, NB_DIR

SEED = 42
# (LaTeX 源文件, 输出文件名不含扩展名) —— 每份都生成 .docx 与渲染版 .pdf
DOC_PIPELINE = [
    ("项目报告.tex", "项目报告_用户电影偏好挖掘与推荐"),
    ("小组汇报稿.tex", "小组汇报稿_用户电影偏好挖掘与推荐"),
]
STAGES = [
    ("stage1_clean.py", "阶段一  数据清洗与探索性分析"),
    ("stage2_tags.py", "阶段二  标签库构建"),
    ("stage3_profile.py", "阶段三  用户画像构建"),
    ("stage4_recommend.py", "阶段四  推荐算法实现与离线评估"),
]


def run(cmd: list[str], cwd: str = BASE) -> int:
    print(f"  $ {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=cwd)


def analysis_stages() -> int:
    t0 = time.time()
    for script, title in STAGES:
        print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")
        code = run([sys.executable, os.path.join("code", script)])
        if code != 0:
            print(f"\n[失败] {script} 返回码 {code}，流程终止。")
            return code
    print(f"\n四个分析阶段全部完成，用时 {time.time() - t0:.0f} 秒。")
    return 0


def build_notebook() -> int:
    print(f"\n{'=' * 68}\n构建分析建模 Notebook\n{'=' * 68}")
    return run([sys.executable, os.path.join("code", "build_notebook.py")])


def build_docs() -> int:
    print(f"\n{'=' * 68}\n构建文档（LaTeX → PDF / DOCX / PPTX）\n{'=' * 68}")
    tex = os.path.join("文档", "项目报告.tex")

    # 1. LaTeX 原生 PDF（文档/项目报告.pdf）
    if run(["xelatex", "-interaction=nonstopmode", tex]) != 0:
        print("[提示] xelatex 失败或未安装，跳过 LaTeX 原生 PDF。")
    else:
        for _ in range(2):
            run(["xelatex", "-interaction=nonstopmode", tex])

    # 2. 逐份文档：pandoc → docx → 后处理 → LibreOffice 渲染 PDF
    for tex_name, out_name in DOC_PIPELINE:
        src = os.path.join("文档", tex_name)
        if not os.path.exists(src):
            print(f"[跳过] 未找到 {src}")
            continue
        if run(["pandoc", src, "-o", os.path.join("文档", f"{out_name}.docx"),
                "--resource-path=文档:输出/图表"]) == 0:
            run([sys.executable, os.path.join("code", "postprocess_docx.py"), out_name])
            run(["soffice", "--headless", "--convert-to", "pdf",
                 os.path.join("文档", f"{out_name}.docx"), "--outdir", "文档"])

    # 3. PPTX（python-pptx → LibreOffice 渲染 PDF）
    if run([sys.executable, os.path.join("code", "build_ppt.py")]) == 0:
        run(["soffice", "--headless", "--convert-to", "pdf",
             os.path.join("文档", "项目汇报_用户电影偏好挖掘与推荐.pptx"),
             "--outdir", "文档"])

    print("\n文档构建完成。")
    return 0


def main() -> int:
    args = sys.argv[1:]
    os.environ["PYTHONHASHSEED"] = str(SEED)
    random_note = f"（随机种子 {SEED}，全部计算在本机完成）"
    print(f"用户电影偏好挖掘与推荐 · 一键复现 {random_note}")

    if "--docs-only" in args:
        rc = build_docs()
    elif "--docs" in args:
        rc = analysis_stages()
        if rc == 0:
            build_notebook()
            rc = build_docs()
    else:
        rc = analysis_stages()
        if rc == 0:
            build_notebook()

    print("\n产物位置：")
    for sub in ("输出/图表", "输出/表格", "输出/数据源", "分析建模", "文档"):
        print(f"  · {os.path.join(BASE, sub)}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
