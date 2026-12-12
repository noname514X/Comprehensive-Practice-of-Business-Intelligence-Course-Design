# -*- coding: utf-8 -*-
"""生成项目汇报 PPT（16:9，12 页）。

用法：.venv/bin/python analysis/src/make_ppt.py
输出：outputs/汇报.pptx
"""
from __future__ import annotations

import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "src"))

OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "analysis" / "figures"
RES = ROOT / "analysis" / "results"


def r3(x) -> str:
    """按「四舍五入」保留 3 位小数，避免 0.9105 被二进制浮点截成 0.910。"""
    return str(Decimal(str(float(x))).quantize(Decimal("0.001"),
                                                 rounding=ROUND_HALF_UP))


def r2(x) -> str:
    return str(Decimal(str(float(x))).quantize(Decimal("0.01"),
                                                 rounding=ROUND_HALF_UP))


def r0(x) -> str:
    return str(int(Decimal(str(float(x))).quantize(Decimal("1"),
                                                   rounding=ROUND_HALF_UP)))

# ------------------------------------------------------------------ 主题色
NAVY = RGBColor(0x1F, 0x3B, 0x73)
ORANGE = RGBColor(0xE8, 0x59, 0x0C)
GRAY = RGBColor(0x5A, 0x63, 0x72)
LIGHT = RGBColor(0xEE, 0xF2, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x22, 0x28, 0x33)
GREEN = RGBColor(0x2B, 0x8A, 0x3E)
RED = RGBColor(0xC9, 0x2A, 0x2A)

FONT = "PingFang SC"
W, H = Inches(13.333), Inches(7.5)


# ------------------------------------------------------------------ 工具
def _set_run(run, size, bold=False, color=DARK, font=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font
    # 东亚字体
    rPr = run._r.get_or_add_rPr()
    from pptx.oxml.ns import qn
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", font)


def add_text(slide, x, y, w, h, text, size=18, bold=False, color=DARK,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.25,
             space_after=6):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    lines = text.split("\n") if isinstance(text, str) else text
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = ln
        _set_run(r, size, bold, color)
    return tb


def add_bullets(slide, x, y, w, h, items, size=17, color=DARK, gap=10,
                bullet_color=ORANGE, line_spacing=1.3):
    """items: list of (text, level) 或 str；支持 **粗体** 片段。"""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    for i, it in enumerate(items):
        if isinstance(it, tuple):
            txt, lvl = it
        else:
            txt, lvl = it, 0
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(gap if lvl == 0 else gap * 0.45)
        p.level = lvl
        txt = txt.replace("`", "")
        # 使用真正的 DrawingML 项目符号：marL/indent 悬挂缩进在 LibreOffice 下才生效
        pPr = p._p.get_or_add_pPr()
        marL = int(Inches(0.24 + 0.22 * lvl))
        pPr.set("marL", str(marL))
        pPr.set("indent", str(-int(Inches(0.24))))
        buChar = pPr.makeelement(
            "{http://schemas.openxmlformats.org/drawingml/2006/main}buChar", {})
        buChar.set("char", "▪" if lvl == 0 else "–")
        buFont = pPr.makeelement(
            "{http://schemas.openxmlformats.org/drawingml/2006/main}buFont", {})
        buFont.set("typeface", "Arial")
        buClr = pPr.makeelement(
            "{http://schemas.openxmlformats.org/drawingml/2006/main}buClr", {})
        srgb = pPr.makeelement(
            "{http://schemas.openxmlformats.org/drawingml/2006/main}srgbClr", {})
        srgb.set("val", "E8590C" if lvl == 0 else "6B7480")
        buClr.append(srgb)
        buFont.set("panose", "020B0604020202020204")
        for el in (buClr, buFont, buChar):
            pPr.append(el)
        # 手动换行：拆成独立段落，续行按正文缩进对齐
        lines = txt.split("\n")
        for k, ln in enumerate(lines):
            if k > 0:
                q = tf.add_paragraph()
                q.line_spacing = line_spacing
                q.space_after = Pt(0)
                q.level = lvl
                qPr = q._p.get_or_add_pPr()
                qPr.set("marL", str(int(Inches(0.26) * (0.4 + 0.6 * lvl))))
                qPr.set("indent", "0")
                tgt = q
            else:
                tgt = p
            for j, seg in enumerate(ln.split("**")):
                if not seg:
                    continue
                r = tgt.add_run()
                r.text = seg
                _set_run(r, size if lvl == 0 else size - 2,
                         bold=(j % 2 == 1),
                         color=NAVY if j % 2 == 1 else color)
    return tb


def add_rect(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
             adj=0.08):
    sp = slide.shapes.add_shape(shape, x, y, w, h)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            sp.adjustments[0] = adj
        except Exception:
            pass
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid()
        sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
        sp.line.width = Pt(1.2)
    sp.shadow.inherit = False
    return sp


def add_box_text(sp, text, size=15, bold=False, color=DARK,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE):
    tf = sp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    text = text.replace("`", "")
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = 1.15
        # 支持 **强调**：奇数段为加粗高亮
        for j, seg in enumerate(ln.split("**")):
            if not seg:
                continue
            r = p.add_run()
            r.text = seg
            _set_run(r, size, bold or (j % 2 == 1),
                     NAVY if (j % 2 == 1) else color)


def title_bar(slide, title, subtitle=None, num=None):
    """统一页眉：左侧色条 + 标题 + 副标题 + 页码。"""
    add_rect(slide, Inches(0.55), Inches(0.42), Inches(0.09), Inches(0.52),
             fill=ORANGE, shape=MSO_SHAPE.RECTANGLE)
    add_text(slide, Inches(0.78), Inches(0.36), Inches(11.2), Inches(0.6),
             title, size=27, bold=True, color=NAVY)
    if subtitle:
        add_text(slide, Inches(0.80), Inches(0.95), Inches(11.2), Inches(0.35),
                 subtitle, size=13.5, color=GRAY)
    add_rect(slide, Inches(0.55), Inches(1.32), Inches(12.23), Pt(1.2),
             fill=RGBColor(0xD9, 0xDE, 0xE7), shape=MSO_SHAPE.RECTANGLE)
    if num is not None:
        add_text(slide, Inches(12.25), Inches(0.42), Inches(0.55), Inches(0.35),
                 str(num), size=13, bold=True, color=RGBColor(0xA8, 0xB2, 0xC0),
                 align=PP_ALIGN.RIGHT)


def new_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def kpi_card(slide, x, y, w, h, value, label, note=None, vcolor=NAVY):
    add_rect(slide, x, y, w, h, fill=LIGHT)
    add_text(slide, x, y + Inches(0.13), w, Inches(0.6), value, size=28,
             bold=True, color=vcolor, align=PP_ALIGN.CENTER)
    add_text(slide, x, y + Inches(0.69), w, Inches(0.3), label, size=12.5,
             color=GRAY, align=PP_ALIGN.CENTER)
    if note:
        add_text(slide, x, y + Inches(1.0), w, Inches(0.28), note, size=10.5,
                 color=GRAY, align=PP_ALIGN.CENTER)


def table(slide, x, y, w, rows, col_w=None, font=12, header_font=12.5,
          row_h=Inches(0.34), header_h=Inches(0.38), highlight_col=None,
          highlight_rows=None, row_fonts=None):
    """rows[0] 为表头。row_fonts: {行号: 字号} 覆盖该行字号。"""
    nr, nc = len(rows), len(rows[0])
    tb = slide.shapes.add_table(nr, nc, x, y, w, header_h + row_h * (nr - 1)).table
    if col_w:
        total = sum(col_w)
        for i, cw in enumerate(col_w):
            tb.columns[i].width = Emu(int(w * cw / total))
    tb.rows[0].height = header_h
    for r in range(1, nr):
        tb.rows[r].height = row_h
    highlight_rows = highlight_rows or []
    row_fonts = row_fonts or {}
    for r in range(nr):
        for c in range(nc):
            cell = tb.cell(r, c)
            cell.text = str(rows[r][c])
            cell.margin_left = cell.margin_right = Inches(0.04)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            is_head = (r == 0)
            rfont = header_font if is_head else row_fonts.get(r, font)
            for para in cell.text_frame.paragraphs:
                para.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
                para.line_spacing = 1.05
                for run in para.runs:
                    _set_run(run, rfont, is_head,
                             WHITE if is_head else (NAVY if (highlight_col is not None and c == highlight_col) else DARK))
            if is_head:
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY
            else:
                cell.fill.solid()
                if r in highlight_rows:
                    cell.fill.fore_color.rgb = RGBColor(0xFD, 0xEB, 0xDC)
                elif r % 2 == 0:
                    cell.fill.fore_color.rgb = RGBColor(0xF6, 0xF8, 0xFB)
                else:
                    cell.fill.fore_color.rgb = WHITE
    return tb


# ================================================================== 页面
def p1_cover(prs):
    s = new_slide(prs)
    add_rect(s, Inches(0), Inches(0), W, H, fill=NAVY, shape=MSO_SHAPE.RECTANGLE)
    add_rect(s, Inches(0), Inches(5.15), W, Inches(0.06), fill=ORANGE,
             shape=MSO_SHAPE.RECTANGLE)
    add_text(s, Inches(1.0), Inches(1.5), Inches(11.3), Inches(0.95),
             "中短期电力资源负荷预测", size=44, bold=True, color=WHITE)
    add_text(s, Inches(1.0), Inches(2.55), Inches(11.3), Inches(0.5),
             "未来 10 天 · 15 分钟粒度负荷预测与日极值预测", size=21,
             color=RGBColor(0xBF, 0xD4, 0xEE))
    add_text(s, Inches(1.0), Inches(3.45), Inches(11.3), Inches(0.9),
             "23089056 孙琉屿   23089057 张伟杰   23089058 王显辰   23089059 熊佳毅",
             size=15, color=RGBColor(0x9F, 0xB6, 0xD6))
    add_text(s, Inches(1.0), Inches(5.55), Inches(11.3), Inches(0.4),
             "回测 MAPE 3.30%    |    R² 0.87    |    预测窗口 2021-09-01 ~ 09-10",
             size=16, bold=True, color=WHITE)
    add_text(s, Inches(1.0), Inches(6.25), Inches(11.3), Inches(0.35),
             "基于任务书 V1.0.0　|　数据区间 2018-01-01 ~ 2021-08-31",
             size=12.5, color=RGBColor(0x8A, 0xA2, 0xC4))


def p2_goal(prs):
    s = new_slide(prs)
    title_bar(s, "任务目标", "来自《中短期电力资源负荷预测项目任务书 V1.0.0》", 2)
    items = [
        ("**预测目标**", 0),
        ("给出该地区电网未来 **10 天**、间隔 **15 分钟**（共 960 点）的负荷预测", 1),
        ("给出未来 10 天每日 **最大负荷、最小负荷及各自出现时刻**", 1),
        ("评估预测精度（MAPE / MAE / RMSE / R²）", 1),
        ("", 0),
        ("**业务价值**", 0),
        ("为机组启停与调度计划提供中期依据，支撑检修安排", 1),
        ("", 0),
        ("**数据基础**（三份附件）", 0),
        ("附件1 区域 15 分钟负荷（128,156 行）｜附件2 逐日气象（1,345 行 / 1,339 天）｜附件3 检修工单（3,077 条）", 1),
        ("", 0),
        ("**技术路线**", 0),
        ("数据准备 → 数据清洗与异常处理 → 特征工程 → 滚动回测与特征消融 → 建模预测 → 极值与可视化", 1),
    ]
    add_bullets(s, Inches(0.85), Inches(1.6), Inches(11.6), Inches(4.3), items,
                size=16, gap=5)
    add_rect(s, Inches(0.85), Inches(5.95), Inches(11.6), Inches(0.8), fill=LIGHT)
    add_box_text(s.shapes[-1],
                 "核心挑战：负荷受季节、气象、检修、休息日多重因素叠加影响，"
                 "且未来 10 天无任何负荷真值可供拟合",
                 size=15, bold=True, color=NAVY)


def p3_data(prs):
    s = new_slide(prs)
    title_bar(s, "数据情况", "三份附件的结构对齐", 3)
    rows = [
        ["数据源", "行数", "时间范围", "粒度"],
        ["附件1 区域负荷", "128,156", "2018-01-01 ~ 2021-08-31", "15 分钟"],
        ["附件2 气象", "1,345", "2018-01-01 ~ 2021-08-31", "逐日"],
        ["附件3 检修工单", "3,077", "2018-01-01 ~ 2021-08-31", "事件"],
        ["待预测负荷", "960", "2021-09-01 ~ 2021-09-10", "15 分钟"],
        ["待预测气象", "91", "2021-09-01 ~ 2021-11-30", "逐日"],
        ["待预测工单", "10", "2021-09-02 ~ 2021-09-10", "事件"],
    ]
    table(s, Inches(0.85), Inches(1.7), Inches(11.6), rows,
          col_w=[3.0, 1.4, 3.6, 1.4], font=13, header_font=14)
    add_bullets(s, Inches(0.85), Inches(4.45), Inches(11.6), Inches(2.3), [
        "全部文件为 **GBK 编码**，列名含全角括号，需转码解析",
        "负荷无重复时间戳、无空值，但时间轴有 **388 个缺口**（0.30%）；补全后主表为 128,544 行",
        "气象 **5 个日期重复**（组内字段一致，去重即可）；工单时间格式 **8 种写法**（`2018-01-01 00:45:00`／`2018年01月30日22:15:00`／`11点`／`11点半`／`11点15`／`19点45分`），容错正则后 **3077 条全部解析成功**",
        "对齐方案：负荷与工单按 15 分钟栅格精确匹配；气象为逐日，采用**当日值向下对齐**（不插值，避免造出虚假的小时级温度波动）",
    ], size=15.5, gap=8)


def p4_difficulty(prs):
    s = new_slide(prs)
    title_bar(s, "数据清洗的三大难点", "任务书特别强调：检修导致的归零/减半是真实工况，不是异常", 4)
    cards = [
        ("① 检修工单：真实工况，不是异常",
         ["1,277 个「全开」点负荷恰为 0\n→ 与工单一一对应，是真实停机",
          "1,800 个「半开」点\n→ 实测约为正常值的 0.50 倍",
          "口径：不删点，把折减从负荷里解耦\n潜在负荷 = 原始值 ÷ 0.51 再建模"]),
        ("② 采集异常：真值本身是坏的",
         ["存在大量「骤降后立刻恢复」的孤立尖刺\n（2019 年最严重，767 个）",
          "与检修必须区别对待\n→ 检修有工单佐证，异常没有",
          "口径：两层检测（稳健 z 分数 + 局部跌落）\n标记 1,270 点，仅置空不删除"]),
        ("③ 气象只有逐日粒度",
         ["附件2 只给当日最高/最低温\n与白天/夜晚天气，无小时数据",
          "无法刻画「午后高温→负荷尖峰」\n的小时级效应",
          "口径：按当日值向下对齐\n并派生 tavg / 日较差 / 制冷指数"]),
    ]
    x = Inches(0.85)
    for i, (h, lines) in enumerate(cards):
        cx = x + Inches(3.93) * i
        add_rect(s, cx, Inches(1.75), Inches(3.63), Inches(4.35), fill=LIGHT)
        add_rect(s, cx, Inches(1.75), Inches(3.63), Inches(0.72), fill=NAVY)
        add_box_text(s.shapes[-1], h, size=15, bold=True, color=WHITE,
                     align=PP_ALIGN.CENTER)
        tb = s.shapes.add_textbox(cx + Inches(0.22), Inches(2.66),
                                  Inches(3.2), Inches(3.3))
        tf = tb.text_frame
        tf.word_wrap = True
        for j, ln in enumerate(lines):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            p.line_spacing = 1.28
            p.space_after = Pt(9)
            for k, seg in enumerate(ln.split("\n")):
                if k > 0:
                    p2 = tf.add_paragraph()
                    p2.line_spacing = 1.28
                    p2.space_after = Pt(9)
                    p = p2
                seg = seg.replace("`", "")
                for j, sub in enumerate(seg.split("**")):
                    if not sub:
                        continue
                    r = p.add_run()
                    r.text = sub
                    _set_run(r, 12.5, bold=(j % 2 == 1) or seg.startswith("口径"),
                             color=NAVY if (j % 2 == 1) else DARK)
    add_rect(s, Inches(0.85), Inches(6.28), Inches(11.6), Inches(0.72),
             fill=RGBColor(0xFD, 0xEB, 0xDC))
    add_box_text(s.shapes[-1],
                 "清洗原则：全部采用「标记 + 置空」，不删除任何时间行 —— 保证 15 分钟时间轴连续、可直接用于递归预测",
                 size=14.5, bold=True, color=RGBColor(0x8A, 0x3E, 0x08))


def p5_method(prs):
    s = new_slide(prs)
    title_bar(s, "建模思路：level-shape 分解", "把叠在一起的多重效应拆开，分别建模", 5)

    # 公式
    add_rect(s, Inches(0.85), Inches(1.62), Inches(11.6), Inches(0.78),
             fill=NAVY)
    add_box_text(s.shapes[-1],
                 "y(t)  =  L(d)  ×  S(d, slot)  ×  (1 + r(t))  ×  M(t)",
                 size=26, bold=True, color=WHITE)

    boxes = [
        ("L(d)  日负荷水平", "LightGBM 回归\n目标：d_mean ÷ 同星期几基线",
         "受季节 / 气象 / 工作日影响", NAVY),
        ("S(d,slot)  日内形态", "(month × day_type × slot)\n分组稳健中位数",
         "96 点曲线形状，无监督统计量", NAVY),
        ("r(t)  乘性残差", "LightGBM 回归\n目标：y ÷ (L×S) − 1",
         "吸收时段级波动", NAVY),
        ("M(t)  检修折减", "全开 → 0\n半开 → 0.51",
         "工单直接给定，确定性", ORANGE),
    ]
    for i, (h, mid, note, c) in enumerate(boxes):
        cx = Inches(0.85) + Inches(2.98) * i
        add_rect(s, cx, Inches(2.72), Inches(2.72), Inches(2.15), fill=LIGHT,
                 line=c)
        add_text(s, cx + Inches(0.1), Inches(2.85), Inches(2.52), Inches(0.42),
                 h, size=15.5, bold=True, color=c, align=PP_ALIGN.CENTER)
        add_text(s, cx + Inches(0.1), Inches(3.35), Inches(2.52), Inches(0.85),
                 mid, size=12.5, color=DARK, align=PP_ALIGN.CENTER)
        add_text(s, cx + Inches(0.1), Inches(4.25), Inches(2.52), Inches(0.5),
                 note, size=11.5, color=GRAY, align=PP_ALIGN.CENTER)
        if i < 3:
            add_text(s, cx + Inches(2.72), Inches(3.36), Inches(0.26),
                     Inches(0.52), "×", size=22, bold=True, color=ORANGE,
                     align=PP_ALIGN.CENTER)

    add_bullets(s, Inches(0.85), Inches(5.15), Inches(11.6), Inches(1.7), [
        "**比值形式**：`target = d_mean ÷ dow_base`（同星期几、排除休息日的历史中位数基线）—— 比值天然吸收季节与星期效应，对节假日/休息日的大幅下移更稳健",
        "**因果性保证**：所有滞后与滚动特征只用预测时点之前的信息；预测 10 天时采用**递归回填**，训练与推理共用同一套特征代码，避免 train-serving skew",
        "**检修不参与拟合**：模型只对潜在负荷建模，检修折减作为乘法因子在最后一步施加 → 回测停机点命中率 **100%**",
    ], size=15, gap=7)


def p6_features(prs):
    s = new_slide(prs)
    title_bar(s, "特征工程与消融结论", "最终特征集 = base + rest_ratio（33 个日级 + 25 个 15 分钟级）", 6)
    rows = [
        ["特征组", "代表特征", "作用"],
        ["日水平滞后", "L1 L2 L3 L7 L14 L28 L56 L364", "严格因果的历史日均负荷"],
        ["极值滞后", "dmax_L1 dmin_L1 dmax_L7 dmin_L7", "历史日最大/最小负荷滞后"],
        ["同星期几基线", "dow_base", "季节与星期效应的吸收基准"],
        ["气象", "tmax tmin tavg temp_range is_rain heat_idx", "温度、日较差、降雨、制冷指数"],
        ["温度距平", "tavg_dev tmax_dev tmin_dev", "相对同月气候基线的偏离"],
        ["休息日折减", "rest_ratio  rest_factor", "数据驱动推断的连续折减比 ★"],
        ["15 分钟残差", "wk1 wk2 lag1 lag4 lag24 lag96 roll_mean_96", "滞后与滚动统计"],
    ]
    table(s, Inches(0.85), Inches(1.62), Inches(11.6), rows,
          col_w=[2.1, 4.4, 3.4], font=12, header_font=13, row_h=Inches(0.37))
    add_bullets(s, Inches(0.85), Inches(4.85), Inches(11.6), Inches(2.1), [
        "**数据驱动日历**：官方节假日日历在本数据上不可靠（调休上班日负荷无异、实际休息日未登记）→ 改为按「同月+同星期几」中位数基线推断偏离比，连续 ≥2 天低于 0.90 判为休息段，历史推断出 **162 个休息日**",
        "**消融结论（8 切点回测）**：`+rest_ratio` 最优 —— MAPE **3.303%**、R² **0.869**；单独的 0/1 休息日标记只有 3.776%，说明模型需要的是「低多少的幅度」而非「是不是休息日」",
        "**cny 特征无任何增益**（+cny 与 base 逐切点完全一致，春节下移已被 rest_ratio 吸收）；**covid 特征反而有害**（3.987% > 3.862%，把特殊低负荷日与普通休息日混为一谈）→ 最终**不含 cny、不含 covid**",
    ], size=14.5, gap=7)


def p7_backtest(prs):
    s = new_slide(prs)
    title_bar(s, "回测指标：8 个滚动切点", "训练截止 T 日 → 递归预测 [T, T+9] 共 10 天，严格模拟真实场景", 7)
    m = pd.read_csv(RES / "backtest_metrics_final.csv")
    rows = [["切点", "n", "停机点", "原始 MAPE", "MAE", "RMSE", "R²", "清洗后 MAPE"]]
    for _, r in m.iterrows():
        rows.append([r["cut"], int(r["n"]), int(r["n_zero"]),
                     r2(r["MAPE"]) + "%", r0(r["MAE"]), r0(r["RMSE"]),
                     r3(r["R2"]), r2(r["MAPE_clean"]) + "%"])
    rows.append(["均值 原始/清洗后", "—", "—",
                 r2(m.MAPE.mean()) + "/" + r2(m.MAPE_clean.mean()) + "%",
                 r0(m.MAE.mean()) + "/" + r0(m.MAE_clean.mean()),
                 r0(m.RMSE.mean()) + "/" + r0(m.RMSE_clean.mean()),
                 r3(m.R2.mean()) + "/" + r3(m.R2_clean.mean()),
                 r2(m.MAPE_clean.mean()) + "%"])
    table(s, Inches(0.85), Inches(1.66), Inches(7.85), rows,
          col_w=[1.62, 0.55, 0.68, 1.22, 1.16, 1.2, 1.22, 1.12], font=10.5,
          header_font=10.5, row_h=Inches(0.335), highlight_rows=[5, 9],
          row_fonts={9: 9.5})

    kpi_card(s, Inches(8.85), Inches(1.66), Inches(3.6), Inches(1.32),
             "3.30%", "8 切点平均 MAPE（清洗后）", "中位 2.42% ｜ 最好 1.64%")
    kpi_card(s, Inches(8.85), Inches(3.12), Inches(3.6), Inches(1.32),
             "0.869", "8 切点平均 R²（清洗后）", "RMSE 9171 kW ｜ MAE 7369 kW",
             vcolor=ORANGE)
    kpi_card(s, Inches(8.85), Inches(4.58), Inches(3.6), Inches(1.32),
             "100%", "检修停机点命中率", "8 个切点全部命中", vcolor=GREEN)

    add_rect(s, Inches(0.85), Inches(5.45), Inches(7.85), Inches(0.42), fill=None,
             line=RGBColor(0xD9, 0xDE, 0xE7), shape=MSO_SHAPE.RECTANGLE)
    add_box_text(s.shapes[-1],
                 "均值行每格两个数值依次为 **原始 / 清洗后**；右侧卡片均为清洗后口径",
                 size=11.5, color=GRAY)

    add_rect(s, Inches(0.85), Inches(6.02), Inches(11.6), Inches(0.92), fill=LIGHT)
    add_box_text(s.shapes[-1],
                 "两个口径：原始 MAPE 均值 6.10% → 清洗后 3.30%（下方均值行已标出）；\n"
                 "差异全部来自 2021-07-31 切点原始 26.89% / 清洗后 5.95% —— 该窗口真值本身是坏的",
                 size=13, bold=True, color=NAVY)


def p8_benchmark(prs):
    s = new_slide(prs)
    title_bar(s, "基准模型对比", "同一窗口 2021-08-22 ~ 08-31（训练截止 08-21），同一口径", 8)
    b = pd.read_csv(RES / "benchmark_models.csv")
    rows = [["模型", "MAPE", "MAE", "RMSE", "R²"]]
    for _, r in b.iterrows():
        rows.append([r["模型"], r2(r["MAPE"]) + "%", r0(r["MAE"]),
                     r0(r["RMSE"]), r3(r["R2"])])
    table(s, Inches(0.85), Inches(1.7), Inches(7.4), rows,
          col_w=[3.4, 1.1, 1.1, 1.2, 1.0], font=13, header_font=13.5,
          row_h=Inches(0.46), highlight_rows=[1])

    add_bullets(s, Inches(8.65), Inches(1.78), Inches(3.9), Inches(3.2), [
        "相对最强基准 Seasonal-7d：\n**MAPE 再降 17%**（1.78% → 1.47%）",
        "**RMSE 降低 44%**（7782 → 4357）\n说明不只是均值更准，曲线形状也拟合更好",
        "Persistence-1d 在周末/节假日直接失效；\n同槽位中位数几乎无判别力（R² ≈ 0）",
    ], size=14, gap=12)

    add_rect(s, Inches(0.85), Inches(5.15), Inches(11.6), Inches(1.85), fill=LIGHT)
    add_text(s, Inches(1.15), Inches(5.32), Inches(11.0), Inches(0.35),
             "误差结构（见 analysis/figures/fig_error_analysis.png）", size=15,
             bold=True, color=NAVY)
    add_bullets(s, Inches(1.15), Inches(5.72), Inches(11.0), Inches(1.2), [
        "误差近似对称、无系统性偏差",
        "按小时 MAPE：凌晨最低（负荷平缓），**傍晚 17~21 时最高**（温度敏感 + 用电高峰叠加）",
        "低负荷段与高峰段的**相对误差更大**（MAPE 指标的固有特性）",
    ], size=13.5, gap=5)


def p9_forecast(prs):
    s = new_slide(prs)
    title_bar(s, "未来 10 天预测结果", "2021-09-01 ~ 2021-09-10，15 分钟粒度，共 960 点", 9)

    # ---- 左半区：三张图互不遮挡
    # 上方大图占满左半区宽度
    s.shapes.add_picture(str(FIG / "fig_fc_curve.png"),
                         Inches(0.50), Inches(1.46), width=Inches(6.32))
    # 下方两张各占左半区的一半
    s.shapes.add_picture(str(FIG / "fig_fc_extremes.png"),
                         Inches(0.50), Inches(4.02), width=Inches(3.12))
    s.shapes.add_picture(str(FIG / "fig_fc_time.png"),
                         Inches(3.70), Inches(4.02), width=Inches(3.12))

    # ---- 右半区：要点收敛到 4 条，字号调小
    add_bullets(s, Inches(7.05), Inches(1.60), Inches(5.55), Inches(3.6), [
        "预测窗口内含 **10 个检修点**\n（4 个全开 → 预测 0；6 个半开 → ×0.51）",
        "日均负荷 **22.2 万 ~ 23.5 万 kW**，\n与 8 月下旬基本持平；天气多云/雷阵雨，\n33~36 ℃，初秋高温期支撑制冷需求",
        "**周末**（9/4、9/5）日最大负荷比工作日均值\n低约 1.2 万 / 2.0 万 kW",
        "交付文件：analysis/results/forecast_10d.csv\n（含 level_pred / shape / resid_pred 分解，可追溯）",
    ], size=13.5, gap=10)

    add_rect(s, Inches(7.05), Inches(5.62), Inches(5.55), Inches(1.0), fill=LIGHT)
    add_box_text(s.shapes[-1],
                 "日最大稳定出现在 **11:00**（10 天全部一致）；\n"
                 "日最小出现在凌晨 **04:30 ~ 05:45**",
                 size=13.5, bold=True, color=NAVY)


def p10_extremes(prs):
    s = new_slide(prs)
    title_bar(s, "每日最大 / 最小负荷及出现时刻", "序列法（从 15 分钟预测聚合）与独立极值模型互为交叉验证", 10)
    e = pd.read_csv(RES / "daily_extremes.csv")
    rows = [["日期", "星期", "类型", "日最大 (kW)", "出现时刻",
             "日最小 (kW)", "出现时刻", "极值模型-最大", "极值模型-最小"]]
    wk = "一二三四五六日"
    for _, r in e.iterrows():
        rows.append([
            r["date"][5:], "周" + wk[int(r["dow"])],
            "工作日" if r["day_type"] == "workday" else "周末",
            "%.0f" % r["series_max"], r["series_max_time"][-5:],
            "%.0f" % r["series_min"], r["series_min_time"][-5:],
            "%.0f" % r["model_max"], "%.0f" % r["model_min"]])
    table(s, Inches(0.85), Inches(1.62), Inches(11.6), rows,
          col_w=[1.25, 0.8, 1.0, 1.5, 1.15, 1.5, 1.15, 1.5, 1.5],
          font=12, header_font=12, row_h=Inches(0.35))

    add_bullets(s, Inches(0.85), Inches(5.5), Inches(11.6), Inches(1.4), [
        "**日最大负荷稳定出现在 11:00**（10 天全部一致）；**日最小负荷出现在凌晨 04:30 ~ 05:45**",
        "两路方法在**负荷量级**上高度一致（最大差 <2.5%、最小差 <3%），但**出现时刻**有分歧 → **建议以序列法为准**",
    ], size=14.5, gap=8)


def p11_limits(prs):
    s = new_slide(prs)
    title_bar(s, "局限与风险", "诚实说明模型的失效边界与改进方向", 11)
    rows = [["风险点", "具体表现", "改进方向"],
            ["休息日误判（最主要失效模式）",
             "2021-04-30 切点误差 6.33%（其他切点的 2~4 倍）；\n"
             "五一假期首日折减不够（高估 5~14%）、调休上班日折减过头（低估 7~11%）",
             "预测窗内每日滚动更新，\n用当日实测刷新日水平模型"],
            ["采集异常是精度头号杀手",
             "历史 1.0% 的点（1,270 个）为坏点，2019 年最严重；\n真值坏点会让 MAPE 从 5.95% 抬到 26.89%",
             "上游加装采集质量校验，\n异常点单独入库不参与训练"],
            ["递归误差累积",
             "第 10 天的滞后特征全部来自模型自身预测而非真值",
             "仅适用于 10 天窗口；\n更长视界需重训或改用直接多步预测"],
            ["气象只有逐日粒度",
             "日内温度波动不可见，无法刻画午后高温→负荷尖峰",
             "若能拿到逐小时气温，\n精度还有提升空间"],
            ["日极值出现时刻判别力有限",
             "序列法 10 天全给 11:00，更像形状轮廓产物；\n极值模型给 11:45~14:45，两者不一致",
             "以「11:00 左右」作调度参考，\n不宜视作精确到 15 分钟的结论"]]
    table(s, Inches(0.85), Inches(1.62), Inches(11.6), rows,
          col_w=[2.6, 5.4, 3.0], font=11, header_font=12, row_h=Inches(0.82))
    add_rect(s, Inches(0.85), Inches(6.02), Inches(11.6), Inches(0.85), fill=LIGHT)
    add_box_text(s.shapes[-1],
                 "另需说明：历史数据仅 2018–2021 四年四个季节，最高气温 38 ℃，预测期最高 36 ℃，未覆盖真正的极端高温工况",
                 size=13.5, bold=True, color=NAVY)


def p12_summary(prs):
    s = new_slide(prs)
    title_bar(s, "结论与交付清单", "", 12)
    add_bullets(s, Inches(0.85), Inches(1.55), Inches(6.5), Inches(4.6), [
        "**方法**：level-shape 分解（L × S × (1+r) × M），\n检修折减解耦、日水平比值化、递归回填保证因果",
        "**特征**：33 个日级 + 25 个 15 分钟级；\n消融证明 `rest_ratio` 最优，cny/covid 有害",
        "**精度**：8 切点回测 MAPE **3.30%**、R² **0.869**；\n同窗口优于全部基准，RMSE 比 Seasonal-7d 低 44%",
        "**产出**：960 点 15 分钟预测 + 10 天日极值与出现时刻",
        "**可复现**：固定随机种子 + LightGBM deterministic，\n5 个脚本一键复跑",
    ], size=15.5, gap=11)

    add_rect(s, Inches(7.55), Inches(1.55), Inches(4.9), Inches(4.55), fill=LIGHT)
    add_text(s, Inches(7.85), Inches(1.7), Inches(4.3), Inches(0.35),
             "交付文件", size=16, bold=True, color=NAVY)
    files = [
        "analysis/results/forecast_10d.csv",
        "analysis/results/daily_extremes.csv",
        "analysis/results/backtest_metrics_final.csv",
        "analysis/results/ablation_features.csv",
        "analysis/figures/fig_forecast_10d.png",
        "analysis/figures/fig_error_analysis.png",
        "analysis/figures/fig_backtest_overview.png",
        "analysis/报告.md",
    ]
    add_bullets(s, Inches(7.85), Inches(2.1), Inches(4.3), Inches(3.85),
                files, size=11, gap=5)

    add_rect(s, Inches(0.85), Inches(6.32), Inches(11.6), Inches(0.75),
             fill=NAVY)
    add_box_text(s.shapes[-1],
                 "结果供调度分析与教学研究参考，正式调度决策须由专业人员复核",
                 size=14.5, bold=True, color=WHITE)


# ================================================================== main
def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    for fn in (p1_cover, p2_goal, p3_data, p4_difficulty, p5_method,
               p6_features, p7_backtest, p8_benchmark, p9_forecast,
               p10_extremes, p11_limits, p12_summary):
        fn(prs)
    out = OUT_DIR / "汇报.pptx"
    prs.save(out)
    print(f"已生成: {out}  （{len(prs.slides.__iter__.__self__._sldIdLst)} 页）")


if __name__ == "__main__":
    main()
