# -*- coding: utf-8 -*-
"""
postprocess_docx.py
修正 pandoc 生成的 docx，使其在 Word / LibreOffice 中排版正常：
  1. 页面设置为 A4，页边距与 LaTeX 源一致（2.8cm / 2.6cm）
  2. 表格宽度设为页面 100%，列宽按内容自动调整，避免溢出与右侧大片留白
  3. 中文字体设为宋体 / 黑体，西文 Times New Roman，保证跨平台一致
  4. 表格标题重复、表头加粗底纹、禁止行内跨页
"""
from __future__ import annotations

import os
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Cm, Emu, Pt, RGBColor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DOC_DIR

A4_W = Cm(21.0)
A4_H = Cm(29.7)
MARGIN_LR = Cm(2.8)
MARGIN_T = Cm(2.8)
MARGIN_B = Cm(2.6)

CN_BODY = "Songti SC"
CN_HEAD = "Heiti SC"
EN_FONT = "Times New Roman"

ACCENT = RGBColor(0x1B, 0x64, 0xBE)
HEADER_BG = "E8F0FB"


def set_cell_bg(cell, color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = tcPr.makeelement(qn("w:shd"), {})
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def set_run_fonts(run, cn: str, en: str) -> None:
    run.font.name = en
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = rPr.makeelement(qn("w:rFonts"), {})
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)


def set_style_fonts(doc: Document) -> None:
    """为所有样式统一设定中西文字体。"""
    for name in ("Normal", "Body Text", "First Paragraph", "Compact",
                 "Plain Text", "Table Caption", "Image Caption", "Source Code"):
        try:
            st = doc.styles[name]
        except KeyError:
            continue
        st.font.name = EN_FONT
        rPr = st.element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = rPr.makeelement(qn("w:rFonts"), {})
            rPr.append(rFonts)
        rFonts.set(qn("w:ascii"), EN_FONT)
        rFonts.set(qn("w:hAnsi"), EN_FONT)
        rFonts.set(qn("w:eastAsia"), CN_BODY)
    for name in ("Heading 1", "Heading 2", "Heading 3", "Heading 4",
                 "Title", "Subtitle"):
        try:
            st = doc.styles[name]
        except KeyError:
            continue
        st.font.name = EN_FONT
        st.font.color.rgb = ACCENT
        rPr = st.element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = rPr.makeelement(qn("w:rFonts"), {})
            rPr.append(rFonts)
        rFonts.set(qn("w:ascii"), EN_FONT)
        rFonts.set(qn("w:hAnsi"), EN_FONT)
        rFonts.set(qn("w:eastAsia"), CN_HEAD)


def fix_sections(doc: Document) -> None:
    for sec in doc.sections:
        sec.page_width = A4_W
        sec.page_height = A4_H
        sec.left_margin = MARGIN_LR
        sec.right_margin = MARGIN_LR
        sec.top_margin = MARGIN_T
        sec.bottom_margin = MARGIN_B


def fix_tables(doc: Document) -> None:
    usable = Emu(A4_W - MARGIN_LR - MARGIN_LR)
    total_tw = int(usable.twips)
    for table in doc.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        tblPr = table._tbl.tblPr
        # 移除 pandoc 写入的固定布局与固定列宽，改为由我们显式指定列宽
        for tag in ("w:tblLayout", "w:tblW", "w:tblInd"):
            for el in tblPr.findall(qn(tag)):
                tblPr.remove(el)
        tblW = tblPr.makeelement(qn("w:tblW"), {})
        tblW.set(qn("w:w"), str(total_tw))
        tblW.set(qn("w:type"), "dxa")
        tblPr.append(tblW)
        layout = tblPr.makeelement(qn("w:tblLayout"), {})
        layout.set(qn("w:type"), "fixed")
        tblPr.append(layout)

        n_cols = max(len(table.columns), 1)
        # 按各列内容长度分配列宽（中文按 2 倍计），并设置最小宽度
        weights = []
        for c in range(n_cols):
            longest = 1
            for row in table.rows:
                cells = row.cells
                if c < len(cells):
                    txt = cells[c].text.strip()
                    w = sum(2 if ord(ch) > 0x2E80 else 1 for ch in txt)
                    longest = max(longest, w)
            weights.append(longest)
        # 抑制超长文本主导：权重开方后归一化
        weights = [w ** 0.5 for w in weights]
        wsum = sum(weights) or 1
        widths = [max(int(total_tw * w / wsum), int(total_tw * 0.07))
                  for w in weights]
        # 调整到总宽恰好
        diff = total_tw - sum(widths)
        widths[widths.index(max(widths))] += diff

        grid = table._tbl.find(qn("w:tblGrid"))
        if grid is not None:
            cols = grid.findall(qn("w:gridCol"))
            for i, col in enumerate(cols):
                if i < len(widths):
                    col.set(qn("w:w"), str(widths[i]))

        for r_idx, row in enumerate(table.rows):
            trPr = row._tr.get_or_add_trPr()
            if r_idx == 0:
                hdr = trPr.makeelement(qn("w:tblHeader"), {})
                trPr.append(hdr)
            for c_idx, cell in enumerate(row.cells):
                tcPr = cell._tc.get_or_add_tcPr()
                if tcPr.find(qn("w:vAlign")) is None:
                    v = tcPr.makeelement(qn("w:vAlign"), {})
                    v.set(qn("w:val"), "center")
                    tcPr.append(v)
                if c_idx < len(widths):
                    for el in tcPr.findall(qn("w:tcW")):
                        tcPr.remove(el)
                    tcW = tcPr.makeelement(qn("w:tcW"), {})
                    tcW.set(qn("w:w"), str(widths[c_idx]))
                    tcW.set(qn("w:type"), "dxa")
                    tcPr.append(tcW)
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(2)
                    p.paragraph_format.space_after = Pt(2)
                    for run in p.runs:
                        set_run_fonts(run, CN_BODY, EN_FONT)
                        run.font.size = Pt(9)
                        if r_idx == 0:
                            run.font.bold = True
            if r_idx == 0:
                for cell in row.cells:
                    set_cell_bg(cell, HEADER_BG)


def fix_body(doc: Document) -> None:
    for p in doc.paragraphs:
        p.paragraph_format.line_spacing = 1.28
        p.paragraph_format.space_after = Pt(4)
        for run in p.runs:
            if run.font.size is None:
                run.font.size = Pt(10.5)
            set_run_fonts(run, CN_BODY, EN_FONT)
        # 标题层级微调
        if p.style.name.startswith("Heading 1"):
            p.paragraph_format.space_before = Pt(16)
            p.paragraph_format.space_after = Pt(7)
        elif p.style.name.startswith("Heading 2"):
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(5)


def process(src: str, dst: str) -> None:
    doc = Document(src)
    set_style_fonts(doc)
    fix_sections(doc)
    fix_tables(doc)
    fix_body(doc)
    doc.save(dst)
    print(f"已处理：{dst}")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "项目报告_用户电影偏好挖掘与推荐"
    src = os.path.join(DOC_DIR, f"{name}.docx")
    dst = os.path.join(DOC_DIR, f"{name}.docx")
    process(src, dst)
