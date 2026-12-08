# -*- coding: utf-8 -*-
"""按内容长度重新分配 DOCX 表格列宽，保证渲染到 PDF 后列宽合理。"""
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.table import WD_TABLE_ALIGNMENT
from pathlib import Path

import sys
DOCX = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("输出/项目报告.docx")
USABLE_CM = 16.0  # A4 21cm - 左右各 2.5cm

doc = Document(DOCX)
for ti, tbl in enumerate(doc.tables):
    ncol = len(tbl.columns)
    # 每列内容最大字符长度（中文按 2 字符计宽）
    weights = []
    for c in range(ncol):
        m = 1
        for row in tbl.rows:
            txt = row.cells[c].text.strip()
            w = sum(2 if ord(ch) > 0x2E80 else 1 for ch in txt)
            m = max(m, min(w, 40))
        weights.append(m)
    # 限制：单列占比不超过 42%，最��� 8%
    total = sum(weights)
    frac = [max(0.08, min(0.42, w / total)) for w in weights]
    s = sum(frac)
    frac = [f / s for f in frac]
    widths = [Cm(USABLE_CM * f) for f in frac]
    tbl.autofit = False
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c in range(ncol):
        for row in tbl.rows:
            row.cells[c].width = widths[c]
        tbl.columns[c].width = widths[c]
    # 关闭单元格自动换行带来的过挤：字号统一 9pt
    for row in tbl.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)
                for r in p.runs:
                    r.font.size = Pt(9)
doc.save(DOCX)
print("列宽已重排：%d 张表" % len(doc.tables))
