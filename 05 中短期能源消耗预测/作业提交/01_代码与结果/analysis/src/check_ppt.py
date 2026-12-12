# -*- coding: utf-8 -*-
"""PPT 布局体检：检查越界、文字溢出、文本框重叠（考虑水平错位与背景容器）。

用法：.venv/bin/python analysis/src/check_ppt.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

ROOT = Path(__file__).resolve().parents[2]
PPTX = ROOT / "outputs" / "汇报.pptx"
EMU = 914400
SW, SH = 13.333, 7.5


def est_height(tf, w_in, default=18):
    """估算文本框实际占用高度（英寸），CJK 按 1 个字宽、ASCII 按 0.55 字宽。"""
    total = 0.0
    for p in tf.paragraphs:
        txt = "".join(r.text for r in p.runs)
        size = max([(r.font.size.pt if r.font.size else default)
                    for r in p.runs] or [default])
        if not txt:
            total += size * 1.2 / 72
            continue
        wid = sum(1.0 if ord(c) > 0x2000 else 0.55 for c in txt)
        cpl = max(1, (w_in * 72) / size)
        lines = max(1, math.ceil(wid / cpl))
        ls = p.line_spacing if isinstance(p.line_spacing, (int, float)) else 1.2
        total += lines * size * ls / 72 + (p.space_after.pt if p.space_after else 0) / 72
    return total


def overlap(a, b):
    """两个矩形是否真正重叠（水平错开 0.05 英寸以上视为不重叠）。"""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 + 0.05 or bx1 <= ax0 + 0.05 or
                ay1 <= by0 + 0.05 or by1 <= ay0 + 0.05)


def main():
    prs = Presentation(PPTX)
    issues = 0
    print(f"文件: {PPTX}")
    print(f"尺寸: {prs.slide_width/EMU:.3f} x {prs.slide_height/EMU:.3f} in "
          f"(宽高比 {prs.slide_width/prs.slide_height:.4f}，16:9 = {16/9:.4f})")
    print(f"页数: {len(prs.slides)}\n")

    for i, s in enumerate(prs.slides, 1):
        # --- 越界
        for sh in s.shapes:
            if sh.left is None:
                continue
            l, t = sh.left / EMU, sh.top / EMU
            r, b = l + sh.width / EMU, t + sh.height / EMU
            if l < -0.01 or t < -0.01 or r > SW + 0.01 or b > SH + 0.01:
                print(f"p{i:02d} [越界] {sh.shape_type} "
                      f"({l:.2f},{t:.2f})-({r:.2f},{b:.2f})")
                issues += 1

        # --- 文本框：溢出 + 出血
        boxes = []
        for sh in s.shapes:
            if not sh.has_text_frame:
                continue
            txt = sh.text_frame.text.strip()
            if not txt:
                continue
            w_in = sh.width / EMU
            h_in = sh.height / EMU
            est = est_height(sh.text_frame, w_in)
            if est > h_in + 0.03:
                print(f"p{i:02d} [文字溢出] 框高 {h_in:.2f} < 需 {est:.2f}  "
                      f"«{txt[:34]}»")
                issues += 1
            if sh.top / EMU + est > SH - 0.02:
                print(f"p{i:02d} [底部出血] {sh.top/EMU+est:.2f}  «{txt[:34]}»")
                issues += 1
            boxes.append((sh.left / EMU, sh.top / EMU,
                          sh.left / EMU + w_in, sh.top / EMU + max(est, h_in),
                          txt))

        # --- 文本框两两重叠（仅比较文本框之间，忽略纯色容器）
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                if overlap(boxes[a][:4], boxes[b][:4]):
                    print(f"p{i:02d} [文本重叠] «{boxes[a][4][:26]}» ↔ "
                          f"«{boxes[b][4][:26]}»")
                    issues += 1

        # --- 表格
        for sh in s.shapes:
            if not sh.has_table:
                continue
            t = sh.table
            th = sum(r.height for r in t.rows) / EMU
            bottom = sh.top / EMU + th
            if bottom > SH - 0.1:
                print(f"p{i:02d} [表格出血] 底部 {bottom:.2f}")
                issues += 1
            for ri, row in enumerate(t.rows):
                for ci, cell in enumerate(row.cells):
                    txt = cell.text.strip()
                    if not txt:
                        continue
                    cw = t.columns[ci].width / EMU
                    need = est_height(cell.text_frame, cw - 0.1, 12)
                    have = row.height / EMU
                    if need > have + 0.03:
                        print(f"p{i:02d} [表格行溢出] r{ri}c{ci} "
                              f"行高 {have:.2f} < 需 {need:.2f}  «{txt[:28]}»")
                        issues += 1
            print(f"p{i:02d} 表格: {len(t.rows)} 行 × {len(t.columns)} 列, "
                  f"高 {th:.2f}\", 底部 {bottom:.2f}\"")

    print(f"\n>>> 问题总数: {issues}")
    return 0 if issues == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
