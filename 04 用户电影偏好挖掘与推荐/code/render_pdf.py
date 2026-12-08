# -*- coding: utf-8 -*-
"""
render_pdf.py
把 docx / pptx 渲染为 PDF。

macOS 上的一个坑：LibreOffice 自带的字体只有 Liberation 系列，
看不到系统中文字体，直接转换会得到满屏"豆腐块"（□□□）。
解决办法是设置 SAL_FONTPATH 指向一个包含中文字体的目录。

本脚本会从系统字体目录挑选所需中文字体，复制到一个临时目录，
再以 SAL_FONTPATH 指向该目录调用 soffice。全程不修改 /Applications。

用法：
    python3 code/render_pdf.py <文件名不含扩展名> [<另一个文件名> ...]
    # 例：python3 code/render_pdf.py 项目报告_用户电影偏好挖掘与推荐
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DOC_DIR

# 系统自带的中文字体（按优先级排列，找到足够多的即可停止复制）
CJK_SOURCES = [
    "/System/Library/Fonts/STHeiti Medium.ttc",       # 黑体：PPT 正文
    "/System/Library/Fonts/Hiragino Sans GB.ttc",     # 冬青黑体：PPT 备选
    "/System/Library/Fonts/Supplemental/Songti.ttc",  # 宋体：DOCX 正文
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
]
# Linux 常见路径（若在 Linux 上复现则用这些）
CJK_SOURCES_LINUX = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]


def collect_fonts(dest: str) -> int:
    """把系统里的中文字体复制到 dest，返回复制的文件数。

    注意：macOS 上 Python 的 shutil.copy2 复制受保护的系统字体会报
    "Operation not permitted"（它做的是 copyfile 而非读数据再写），
    所以这里改用系统 cp 命令。
    """
    os.makedirs(dest, exist_ok=True)
    n = 0
    for src in CJK_SOURCES + CJK_SOURCES_LINUX:
        if not os.path.exists(src):
            continue
        dst = os.path.join(dest, os.path.basename(src))
        if os.path.exists(dst):
            n += 1
            continue
        rc = subprocess.call(["cp", src, dst])
        if rc == 0:
            n += 1
        else:
            print(f"[提示] 无法复制字体 {src}")
    return n


def render(name: str) -> int:
    """把 文档/<name>.(docx|pptx) 渲染为 文档/<name>.pdf"""
    src = None
    for ext in (".docx", ".pptx"):
        cand = os.path.join(DOC_DIR, name + ext)
        if os.path.exists(cand):
            src = cand
            break
    if src is None:
        print(f"[跳过] 未找到 {name}.docx / {name}.pptx")
        return 1

    # 字体缓存放在项目内的临时目录（macOS 沙箱不允许往系统临时目录拷字体）
    font_dir = tempfile.mkdtemp(prefix=".lo_fonts_", dir=os.path.dirname(DOC_DIR))
    n = collect_fonts(font_dir)
    env = dict(os.environ)
    if n:
        env["SAL_FONTPATH"] = font_dir
    else:
        print("[提示] 未找到系统中文字体，转换结果可能出现方块。")

    try:
        subprocess.call(
            ["soffice", "--headless", "--convert-to", "pdf", src, "--outdir", DOC_DIR],
            env=env, cwd=DOC_DIR,
        )
    finally:
        shutil.rmtree(font_dir, ignore_errors=True)

    out = os.path.join(DOC_DIR, name + ".pdf")
    if os.path.exists(out):
        print(f"[完成] {out}")
        return 0
    print(f"[失败] 未生成 {out}")
    return 1


if __name__ == "__main__":
    names = sys.argv[1:]
    if not names:
        names = ["项目报告_用户电影偏好挖掘与推荐",
                 "小组汇报稿_用户电影偏好挖掘与推荐",
                 "项目汇报_用户电影偏好挖掘与推荐"]
    rc = 0
    for nm in names:
        rc |= render(nm)
    raise SystemExit(rc)
