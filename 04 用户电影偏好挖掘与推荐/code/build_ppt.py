# -*- coding: utf-8 -*-
"""
build_ppt.py
生成项目汇报 PPT（16:9，13.333in × 7.5in）。

设计要点：
  · 统一视觉系统：蓝色主色 + 4 套辅助色，标题栏 + 内容区的版式规范
  · 中文字体走 latin / ea / cs 三重设置，保证 PowerPoint 与
    LibreOffice 渲染均正常
  · 全部数据图表直接复用 输出/图表/ 下由分析阶段生成的真图
"""
from __future__ import annotations

import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE, DOC_DIR, FIG_DIR

# ---------------------------------------------------------------- 视觉规范
W, H = Inches(13.333), Inches(7.5)
C_PRIMARY = RGBColor(0x25, 0x7D, 0xE0)
C_DARK = RGBColor(0x0E, 0x3D, 0x7E)
C_DEEP = RGBColor(0x10, 0x2A, 0x43)
C_ORANGE = RGBColor(0xF4, 0x72, 0x30)
C_AQUA = RGBColor(0x00, 0xB8, 0x94)
C_YELLOW = RGBColor(0xF2, 0xA6, 0x00)
C_INK = RGBColor(0x19, 0x19, 0x19)
C_INK2 = RGBColor(0x66, 0x66, 0x66)
C_LIGHT = RGBColor(0xE8, 0xF0, 0xFB)
C_LIGHT2 = RGBColor(0xF4, 0xF8, 0xFD)
C_LINE = RGBColor(0xD8, 0xE2, 0xF0)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

CN = "Heiti SC"          # 中文：macOS/Windows 通用黑体
CN_ALT = "Songti SC"       # 中文备选：宋体
EN = "Arial"              # 西文

MEMBERS = "23089056 孙琉屿｜23089057 张伟杰｜23089058 王显辰｜23089059 熊佳毅"


# ---------------------------------------------------------------- 基础工具
def set_run(run, text=None, size=18, bold=False, color=C_INK, font=CN):
    if text is not None:
        run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = EN
    rPr = run._r.get_or_add_rPr()
    for tag, face in (("a:latin", EN), ("a:ea", font), ("a:cs", font)):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", face)


def textbox(slide, x, y, w, h, wrap=True, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = 0
    return tb, tf


def para(tf, text, size=18, bold=False, color=C_INK, align=PP_ALIGN.LEFT,
         space_after=6, space_before=0, first=False, font=CN, line=1.25):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    p.line_spacing = line
    r = p.add_run()
    set_run(r, text, size, bold, color, font)
    return p


def rect(slide, x, y, w, h, fill=None, line=None, line_w=1.0):
    from pptx.enum.shapes import MSO_SHAPE
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_w)
    sh.shadow.inherit = False
    return sh


def picture(slide, name, x, y, w=None, h=None):
    path = os.path.join(FIG_DIR, name)
    if not os.path.exists(path):
        return None
    return slide.shapes.add_picture(path, x, y, width=w, height=h)


def picture_fit(slide, name, x, y, bw, bh, align="center"):
    """等比缩放把图片放进 (bw, bh) 盒子内并居中，返回实际占用的 (x, y, w, h)。"""
    from PIL import Image
    path = os.path.join(FIG_DIR, name)
    if not os.path.exists(path):
        return None
    iw, ih = Image.open(path).size
    ratio = iw / ih
    w = bw
    h = int(w / ratio)
    if h > bh:
        h = bh
        w = int(h * ratio)
    px = x + (bw - w) // 2 if align == "center" else x
    py = y + (bh - h) // 2
    slide.shapes.add_picture(path, px, py, width=w, height=h)
    return px, py, w, h


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


# ---------------------------------------------------------------- 版式组件
def header(slide, kicker, title, num=None):
    """标准内容页页眉：左侧蓝色竖条 + 章节标签 + 主标题。"""
    rect(slide, Inches(0.62), Inches(0.52), Inches(0.075), Inches(0.86), fill=C_PRIMARY)
    _, tf = textbox(slide, Inches(0.86), Inches(0.48), Inches(11.2), Inches(0.34))
    para(tf, kicker, size=13, bold=True, color=C_PRIMARY, first=True, space_after=0)
    _, tf2 = textbox(slide, Inches(0.86), Inches(0.79), Inches(11.2), Inches(0.6))
    para(tf2, title, size=27, bold=True, color=C_DEEP, first=True, space_after=0)
    rect(slide, Inches(0.62), Inches(1.52), Inches(12.1), Inches(0.018), fill=C_LINE)
    if num:
        _, tf3 = textbox(slide, Inches(12.1), Inches(0.52), Inches(0.62), Inches(0.4))
        para(tf3, num, size=13, bold=True, color=C_INK2, align=PP_ALIGN.RIGHT,
             first=True, space_after=0)


def footer(slide, note=None):
    rect(slide, Inches(0.62), Inches(6.98), Inches(12.1), Inches(0.014), fill=C_LINE)
    _, tf = textbox(slide, Inches(0.62), Inches(7.06), Inches(9.5), Inches(0.34))
    para(tf, note or "基于机器学习的用户电影偏好挖掘与推荐研究 · 商务智能综合实训",
         size=10, color=C_INK2, first=True, space_after=0)
    _, tf2 = textbox(slide, Inches(8.6), Inches(7.06), Inches(4.12), Inches(0.3),
                     wrap=False)
    para(tf2, MEMBERS, size=7.5, color=C_INK2, align=PP_ALIGN.RIGHT,
         first=True, space_after=0)


def card(slide, x, y, w, h, title, body, accent=C_PRIMARY, num=None,
         title_size=16, body_size=12.5):
    """带顶部彩条的信息卡片。"""
    rect(slide, x, y, w, h, fill=C_WHITE, line=C_LINE, line_w=1.0)
    rect(slide, x, y, w, Inches(0.055), fill=accent)
    pad = Inches(0.2)
    _, tf = textbox(slide, x + pad, y + Inches(0.19), w - 2 * pad, Inches(0.34))
    if num:
        p = tf.paragraphs[0]
        p.space_after = Pt(0)
        r = p.add_run()
        set_run(r, num + "  ", 13, True, accent)
        r2 = p.add_run()
        set_run(r2, title, title_size, True, C_DEEP)
    else:
        para(tf, title, title_size, True, C_DEEP, first=True, space_after=0)
    _, tf2 = textbox(slide, x + pad, y + Inches(0.62), w - 2 * pad, h - Inches(0.78))
    para(tf2, body, body_size, False, C_INK2, first=True, space_after=0, line=1.35)


def stat(slide, x, y, w, h, value, label, color=C_PRIMARY):
    """关键指标卡片。"""
    rect(slide, x, y, w, h, fill=C_LIGHT2, line=C_LINE, line_w=1.0)
    _, tf = textbox(slide, x + Inches(0.16), y + Inches(0.16), w - Inches(0.32),
                    Inches(0.62), anchor=MSO_ANCHOR.MIDDLE)
    para(tf, value, 30, True, color, align=PP_ALIGN.CENTER, first=True, space_after=0)
    _, tf2 = textbox(slide, x + Inches(0.14), y + h - Inches(0.56),
                     w - Inches(0.28), Inches(0.42))
    para(tf2, label, 11.5, False, C_INK2, align=PP_ALIGN.CENTER, first=True,
         space_after=0, line=1.2)


def bullets(slide, x, y, w, h, items, size=14.5, gap=9, color=C_INK):
    _, tf = textbox(slide, x, y, w, h)
    for i, it in enumerate(items):
        if isinstance(it, tuple):
            head, body = it
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(gap)
            p.line_spacing = 1.3
            r = p.add_run()
            set_run(r, "▍", size, True, C_PRIMARY)
            r2 = p.add_run()
            set_run(r2, head, size, True, C_DEEP)
            r3 = p.add_run()
            set_run(r3, body, size, False, color)
        else:
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(gap)
            p.line_spacing = 1.32
            r = p.add_run()
            set_run(r, "•  ", size, True, C_PRIMARY)
            r2 = p.add_run()
            set_run(r2, it, size, False, color)
    return tf


def caption(slide, x, y, w, text, size=11):
    _, tf = textbox(slide, x, y, w, Inches(0.3))
    para(tf, text, size, False, C_INK2, first=True, space_after=0)


# ================================================================ 幻灯片
def build() -> str:
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H

    # ---------------- 1 封面 ----------------
    s = blank(prs)
    rect(s, 0, 0, W, H, fill=C_DEEP)
    rect(s, 0, 0, Inches(0.16), H, fill=C_PRIMARY)
    # 装饰：右上角三色阶梯方块
    for i, (col, sz) in enumerate([(C_PRIMARY, 2.05), (C_ORANGE, 1.5), (C_AQUA, 0.95)]):
        rect(s, W - Inches(2.9) + Inches(1.12) * i, Inches(0.62) + Inches(0.62) * i,
             Inches(sz), Inches(sz), fill=col)
    _, tf = textbox(s, Inches(1.15), Inches(1.55), Inches(10.6), Inches(0.4))
    para(tf, "商务智能综合实训 · 项目实战", 15, True, RGBColor(0x8F, 0xC0, 0xF5),
         first=True, space_after=0)
    _, tf = textbox(s, Inches(1.15), Inches(2.1), Inches(11.0), Inches(1.9))
    para(tf, "基于机器学习的", 40, True, C_WHITE, first=True, space_after=4, line=1.12)
    para(tf, "用户电影偏好挖掘与推荐研究", 40, True, C_WHITE, space_after=0, line=1.12)
    rect(s, Inches(1.15), Inches(4.32), Inches(1.5), Inches(0.045), fill=C_PRIMARY)
    _, tf = textbox(s, Inches(1.15), Inches(4.62), Inches(10.8), Inches(0.72))
    para(tf, "数据治理 → 标签库 → 用户画像 → 协同过滤推荐", 17, False,
         RGBColor(0xC9, 0xDC, 0xF0), first=True, space_after=0)
    _, tf = textbox(s, Inches(1.15), Inches(5.62), Inches(10.8), Inches(0.9))
    para(tf, "小组成员", 12, True, RGBColor(0x8F, 0xC0, 0xF5), first=True, space_after=5)
    para(tf, MEMBERS, 14.5, False, C_WHITE, space_after=0)
    _, tf = textbox(s, Inches(1.15), Inches(6.72), Inches(10.8), Inches(0.36))
    para(tf, "《用户电影偏好挖掘与推荐研究项目任务书 V1.0.0》　|　华南某广电运营数据",
         11.5, False, RGBColor(0x8F, 0xC0, 0xF5), first=True, space_after=0)

    # ---------------- 2 目录 ----------------
    s = blank(prs)
    header(s, "CONTENTS", "汇报提纲", "02")
    items = [
        ("01", "项目背景与目标", "业务背景、总体目标、四项具体目标拆解", C_PRIMARY),
        ("02", "数据说明", "七张原始表概览、关键字段与两个隐蔽数据陷阱", C_ORANGE),
        ("03", "技术方案", "四层分析框架、技术选型、三类推荐算法与参数", C_AQUA),
        ("04", "数据清洗与探索", "八项清洗规则、保留率 89.22%、六组 EDA 发现", C_YELLOW),
        ("05", "标签库与用户画像", "产品/客户双标签库 MECE 设计、三段式画像", C_PRIMARY),
        ("06", "推荐算法与评估", "ItemCF / Tag-Based / 热度兜底与离线评估结果", C_ORANGE),
        ("07", "难点、结论与展望", "七项难点应对、核心结论、业务价值与局限", C_AQUA),
    ]
    x0, y0 = Inches(0.9), Inches(1.95)
    for i, (no, title, sub, col) in enumerate(items):
        y = y0 + Inches(0.68) * i
        rect(s, x0, y, Inches(0.52), Inches(0.52), fill=col)
        _, tf = textbox(s, x0, y + Inches(0.06), Inches(0.52), Inches(0.4))
        para(tf, no, 15, True, C_WHITE, align=PP_ALIGN.CENTER, first=True, space_after=0)
        _, tf = textbox(s, x0 + Inches(0.78), y + Inches(0.02), Inches(4.2), Inches(0.34))
        para(tf, title, 17, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, x0 + Inches(5.1), y + Inches(0.08), Inches(6.6), Inches(0.34))
        para(tf, sub, 12.5, False, C_INK2, first=True, space_after=0)
        if i < len(items) - 1:
            rect(s, x0, y + Inches(0.6), Inches(11.6), Inches(0.012), fill=C_LINE)
    footer(s)

    # ---------------- 3 项目背景与目标 ----------------
    s = blank(prs)
    header(s, "01  背景与目标", "项目背景与目标", "03")
    card(s, Inches(0.62), Inches(1.82), Inches(6.0), Inches(1.62),
         "业务背景",
         "移动互联网分流下，广电运营商需从海量直播、点播、回看收视行为及订购、账单数据中"
         "挖掘用户偏好，以个性化推荐提升转化与用户生命周期价值。",
         C_PRIMARY, "背景")
    card(s, Inches(6.86), Inches(1.82), Inches(5.86), Inches(1.62),
         "项目价值",
         "业务价值：家庭用户收视偏好画像，支撑个性化推荐与潜在用户挖掘；\n"
         "技术价值：完整实践多源数据治理、标签体系与 ItemCF / Tag-Based 推荐；\n"
         "社会价值：帮助用户更快发现感兴趣内容。",
         C_AQUA, "价值")
    _, tf = textbox(s, Inches(0.62), Inches(3.66), Inches(12.1), Inches(0.34))
    para(tf, "四项具体目标与完成情况", 16, True, C_DEEP, first=True, space_after=0)
    goals = [
        ("① 数据探索与预处理", "7 张表全量清洗，过滤特殊线路与政企用户，处理待机无效与重复收视", C_PRIMARY),
        ("② 构建标签库", "产品标签 12 类形态×49 类题材；客户标签 36 字段四维度", C_ORANGE),
        ("③ 构建用户画像", "1,970 户画像：概览段 + 兴趣段 + 摘要段", C_AQUA),
        ("④ 推荐算法实现", "ItemCF + Tag-Based/TF-IDF + 热度兜底，离线评估达标", C_YELLOW),
    ]
    for i, (t, b, col) in enumerate(goals):
        x = Inches(0.62) + Inches(3.09) * i
        rect(s, x, Inches(4.1), Inches(2.85), Inches(1.62), fill=C_LIGHT2, line=C_LINE)
        rect(s, x, Inches(4.1), Inches(2.85), Inches(0.05), fill=col)
        _, tf = textbox(s, x + Inches(0.2), Inches(4.3), Inches(2.45), Inches(0.4))
        para(tf, t, 14, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, x + Inches(0.2), Inches(4.82), Inches(2.45), Inches(0.8))
        para(tf, b, 11.5, False, C_INK2, first=True, space_after=0, line=1.32)
    _, tf = textbox(s, Inches(0.62), Inches(5.98), Inches(12.1), Inches(0.78))
    para(tf, "总体目标：以 Python 完成广电多源数据治理、标签库与用户画像构建，"
             "实现协同过滤与流行度/标签推荐，输出可解释的推荐结果。",
         13.5, False, C_INK, first=True, space_after=0, line=1.3)
    footer(s)

    # ---------------- 4 数据说明 ----------------
    s = blank(prs)
    header(s, "02  数据说明", "数据说明：七张原始表", "04")
    rows = [
        ("media_index1.csv", "收视明细（GBK）", "4,246,720", "2,000",
         "频道、起止时间、观看时长、点播/直播标题、播控分类"),
        ("mmconsume_billevents.csv", "账单事件", "232,912", "2,000",
         "费用代码、账期、应缴金额、终端号"),
        ("mmconsume_payevents.csv", "支付事件", "154,667", "1,992",
         "支付时间、支付方式、受理渠道"),
        ("order_index.csv", "订购记录", "52,256", "1,993",
         "订购产品名、业务状态、生效/失效日期"),
        ("mediamatch_userevents.csv", "用户状态事件", "15,660", "1,991",
         "运行状态：正常 / 欠费暂停 / 主动暂停 / 创建"),
        ("table_TV.csv", "节目-类型字典", "232", "—", "节目名称 → 类型"),
        ("table_livelabel.csv", "直播栏目标签字典", "2,703", "—",
         "频道×星期×时段 → 栏目类型、内容三级、语言、适用人群"),
    ]
    x0, y0 = Inches(0.62), Inches(1.9)
    widths = [Inches(3.5), Inches(1.9), Inches(1.35), Inches(1.1), Inches(4.25)]
    headers = ["表名", "说明", "记录数", "用户数", "关键内容"]
    cx = x0
    for w, h in zip(widths, headers):
        rect(s, cx, y0, w, Inches(0.42), fill=C_DARK)
        _, tf = textbox(s, cx + Inches(0.12), y0 + Inches(0.1), w - Inches(0.24), Inches(0.28))
        para(tf, h, 12, True, C_WHITE, first=True, space_after=0)
        cx += w
    for i, r in enumerate(rows):
        yy = y0 + Inches(0.42) + Inches(0.485) * i
        bg = C_LIGHT2 if i % 2 == 0 else C_WHITE
        cx = x0
        for j, (w, v) in enumerate(zip(widths, r)):
            rect(s, cx, yy, w, Inches(0.485), fill=bg, line=C_LINE, line_w=0.6)
            _, tf = textbox(s, cx + Inches(0.12), yy + Inches(0.05), w - Inches(0.24),
                            Inches(0.4), anchor=MSO_ANCHOR.MIDDLE)
            para(tf, v, 11 if j == 4 else 11.5, j == 0,
                 C_DEEP if j == 0 else C_INK, first=True, space_after=0, line=1.2)
            cx += w
    footer(s)

    # ---------------- 5 两个数据陷阱 ----------------
    s = blank(prs)
    header(s, "02  数据说明", "关键发现：两个必须澄清的数据陷阱", "05")
    card(s, Inches(0.62), Inches(1.82), Inches(6.0), Inches(2.74),
         "duration 字段单位是毫秒，不是秒",
         "单次观看时长数值高达 17,952,000，与常识严重不符。\n"
         "验证：将 duration ÷ 1000 与 (end_time − origin_time)（秒）逐行比对，"
         "99.99% 的记录完全吻合（差值 ≤ 5 秒），据此确认原始单位为毫秒。\n"
         "影响：若不换算，全部观看时长标签将放大 1000 倍，直接导致用户分层与"
         "消费关联分析失效。",
         C_ORANGE, "陷阱 ①", body_size=11.5)
    card(s, Inches(6.86), Inches(1.82), Inches(5.86), Inches(2.74),
         "EPG 关联冗余造成的“假重复”",
         "对 (用户, 频道, 起止时间) 分组，发现 33.5 万组对应多个节目标题，初看像重复收视。\n"
         "验证：这些组内 duration 完全相同，聚合到 (频道, 起止时间) 粒度后，"
         "跨用户主节目映射 100% 一致 —— 是同一次收视事件因 EPG 冗余被重复落库。\n"
         "影响：若按“标题不同即保留”，将引入约 7.7% 的虚假重复交互，"
         "抬高共现矩阵、污染 ItemCF 相似度。",
         C_YELLOW, "陷阱 ②", body_size=11.5)
    rect(s, Inches(0.62), Inches(4.74), Inches(12.1), Inches(1.94), fill=C_LIGHT,
         line=C_LINE)
    _, tf = textbox(s, Inches(0.92), Inches(4.92), Inches(11.5), Inches(0.34))
    para(tf, "应对措施：两步归并去重", 16, True, C_DEEP, first=True, space_after=0)
    steps = [
        ("STEP 1", "按 (频道, 起止时间) 归并", "取全库出现频次最高的节目作为该时段的主节目\n（已验证：跨用户 100% 一致）"),
        ("STEP 2", "按主键去重", "以 (用户, 频道, 起止时间, 资源类型) 为主键去重，\n既消除重复又不丢失真实观看时长"),
        ("结果", "剔除 379,159 条冗余", "清洗后物品数由 9,198 提升至 15,182，\n点播内容得以完整保留"),
    ]
    for i, (tag, t, b) in enumerate(steps):
        x = Inches(0.92) + Inches(3.92) * i
        _, tf = textbox(s, x, Inches(5.38), Inches(3.62), Inches(0.28))
        para(tf, tag, 11, True, C_PRIMARY, first=True, space_after=0)
        _, tf = textbox(s, x, Inches(5.66), Inches(3.62), Inches(0.3))
        para(tf, t, 14, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, x, Inches(6.0), Inches(3.62), Inches(0.6))
        para(tf, b, 10.5, False, C_INK2, first=True, space_after=0, line=1.26)
    footer(s)

    # ---------------- 6 技术方案框架 ----------------
    s = blank(prs)
    header(s, "03  技术方案", "分析建模框架与技术选型", "06")
    layers = [
        ("分析层", "时间切分离线评估（Precision / Recall / NDCG / HitRate）、覆盖率与多样性分析、样例解读", C_AQUA),
        ("推荐层", "ItemCF 协同过滤 + Tag-Based/TF-IDF + 热度兜底，三路召回归一化加权融合", C_YELLOW),
        ("画像层", "以家庭/用户为单位聚合标签，生成题材画像、形态画像、频道画像、内容清单与画像摘要", C_ORANGE),
        ("标签层", "产品标签库（内容形态 / 题材 / 热度 / 时长档 / 年代）与客户标签库（基本 / 业务 / 兴趣 / 分层）", C_PRIMARY),
        ("数据层", "收视明细、账单/订单/支付、用户状态、直播与点播标签字典；统一编码、去重、过滤", C_DARK),
    ]
    for i, (name, desc, col) in enumerate(layers):
        y = Inches(1.88) + Inches(0.92) * i
        rect(s, Inches(0.62), y, Inches(1.85), Inches(0.78), fill=col)
        _, tf = textbox(s, Inches(0.62), y + Inches(0.22), Inches(1.85), Inches(0.4))
        para(tf, name, 16, True, C_WHITE, align=PP_ALIGN.CENTER, first=True, space_after=0)
        rect(s, Inches(2.47), y, Inches(6.0), Inches(0.78), fill=C_LIGHT2, line=C_LINE)
        _, tf = textbox(s, Inches(2.68), y + Inches(0.16), Inches(5.6), Inches(0.5),
                        anchor=MSO_ANCHOR.MIDDLE)
        para(tf, desc, 12, False, C_INK, first=True, space_after=0, line=1.28)
    tech = [
        ("Python 3.13", "分析与建模"),
        ("pandas / NumPy", "大规模行为数据处理"),
        ("SciPy csr_matrix", "稀疏矩阵与快速乘法"),
        ("ItemCF / TF-IDF", "协同过滤与标签推荐"),
        ("matplotlib / seaborn", "17 张分析图表"),
        ("XeLaTeX + pandoc", "报告 / PPT / PDF 生成"),
    ]
    _, tf = textbox(s, Inches(8.75), Inches(1.88), Inches(4.0), Inches(0.32))
    para(tf, "技术选型", 15, True, C_DEEP, first=True, space_after=0)
    for i, (t, b) in enumerate(tech):
        y = Inches(2.32) + Inches(0.72) * i
        rect(s, Inches(8.75), y, Inches(3.97), Inches(0.6), fill=C_WHITE, line=C_LINE)
        rect(s, Inches(8.75), y, Inches(0.05), Inches(0.6), fill=C_PRIMARY)
        _, tf = textbox(s, Inches(8.98), y + Inches(0.08), Inches(3.6), Inches(0.24))
        para(tf, t, 12.5, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, Inches(8.98), y + Inches(0.32), Inches(3.6), Inches(0.24))
        para(tf, b, 10.5, False, C_INK2, first=True, space_after=0)
    footer(s)

    # ---------------- 7 三类算法 ----------------
    s = blank(prs)
    header(s, "03  技术方案", "三类推荐算法与关键参数", "07")
    algos = [
        ("ItemCF 物品协同过滤",
         "余弦相似度 + 近邻投票\n"
         "score(u,i) = Σⱼ sim(i,j)·r(u,j)\n"
         "适用：有行为历史的主流用户",
         "精度最高\nP@10 = 0.3749", C_PRIMARY),
        ("Tag-Based / TF-IDF",
         "用户兴趣标签向量 × 物品标签向量\n"
         "以 IDF 加权的余弦匹配\n"
         "适用：兴趣标签清晰、行为稀疏的用户",
         "覆盖最广\n唯一物品 4,086", C_ORANGE),
        ("热度兜底 Popularity",
         "切分点前 30 天窗口\n"
         "log(1+用户数) × log(1+时长) 排序\n"
         "适用：低活用户与冷启动过渡",
         "稳定可靠\n命中率 0.6527", C_AQUA),
    ]
    for i, (t, b, k, col) in enumerate(algos):
        x = Inches(0.62) + Inches(4.12) * i
        rect(s, x, Inches(1.86), Inches(3.85), Inches(3.15), fill=C_WHITE, line=C_LINE)
        rect(s, x, Inches(1.86), Inches(3.85), Inches(0.055), fill=col)
        _, tf = textbox(s, x + Inches(0.24), Inches(2.1), Inches(3.4), Inches(0.36))
        para(tf, t, 15, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, x + Inches(0.24), Inches(2.58), Inches(3.4), Inches(1.4))
        para(tf, b, 11.5, False, C_INK2, first=True, space_after=0, line=1.35)
        rect(s, x + Inches(0.24), Inches(4.12), Inches(3.4), Inches(0.68), fill=C_LIGHT2)
        _, tf = textbox(s, x + Inches(0.4), Inches(4.2), Inches(3.1), Inches(0.55),
                        anchor=MSO_ANCHOR.MIDDLE)
        para(tf, k, 11.5, True, col, first=True, space_after=0, line=1.3)
    _, tf = textbox(s, Inches(0.62), Inches(5.24), Inches(12.1), Inches(0.32))
    para(tf, "关键参数（全部集中于 code/common.py，支持一键复现）", 15, True, C_DEEP,
         first=True, space_after=0)
    params = [
        ("TOP_N", "10", "最终推荐条数"),
        ("TIME_CUTOFF", "2018-05-26", "离线评估时间切分点"),
        ("MIN_ITEM_USERS", "3", "物品最少观看用户数"),
        ("MIN_USER_ITEMS", "5", "用户最少有效物品数"),
        ("IUF_ALPHA", "0.2", "IUF 惩罚指数（离线寻优）"),
    ]
    for i, (k, v, d) in enumerate(params):
        x = Inches(0.62) + Inches(2.45) * i
        rect(s, x, Inches(5.66), Inches(2.28), Inches(1.0), fill=C_LIGHT2, line=C_LINE)
        _, tf = textbox(s, x + Inches(0.14), Inches(5.76), Inches(2.0), Inches(0.26))
        para(tf, k, 10.5, True, C_PRIMARY, first=True, space_after=0)
        _, tf = textbox(s, x + Inches(0.14), Inches(6.02), Inches(2.0), Inches(0.3))
        para(tf, v, 15, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, x + Inches(0.14), Inches(6.34), Inches(2.0), Inches(0.26))
        para(tf, d, 9.5, False, C_INK2, first=True, space_after=0)
    footer(s)

    # ---------------- 8 清洗结果 ----------------
    s = blank(prs)
    header(s, "04  数据清洗与探索", "数据清洗：八项规则与 89.22% 保留率", "08")
    picture_fit(s, "01_数据清洗漏斗.png", Inches(0.62), Inches(1.82),
                Inches(7.35), Inches(4.4))
    caption(s, Inches(0.62), Inches(6.34), Inches(7.35), "各清洗规则的剔除量对比")
    rules = [
        ("时间规范化", "解析起止时间，丢弃无法解析的记录", "0"),
        ("无效时长", "duration ≤ 0 的空记录", "1,419"),
        ("切台噪声", "单次观看 < 10 秒", "26,248"),
        ("待机剔除", "会话跨度 > 4 小时或远大于观看时长", "53"),
        ("重复收视", "主键去重（经 EPG 冗余归并后）", "379,159"),
        ("特殊线路", "纯音频广播线路（10 条）", "1,182"),
        ("政企用户", "EE级/HB级 或 owner_code ∈ {1,5,9}", "37,636"),
        ("孤儿记录", "订购表中无档案的用户", "12,210"),
    ]
    x0, y0 = Inches(8.28), Inches(1.84)
    rect(s, x0, y0, Inches(4.44), Inches(0.36), fill=C_DARK)
    _, tf = textbox(s, x0 + Inches(0.12), y0 + Inches(0.06), Inches(4.2), Inches(0.26))
    para(tf, "处理规则　　　　　　　　　剔除量", 11, True, C_WHITE, first=True, space_after=0)
    for i, (t, d, v) in enumerate(rules):
        yy = y0 + Inches(0.36) + Inches(0.51) * i
        bg = C_LIGHT2 if i % 2 == 0 else C_WHITE
        rect(s, x0, yy, Inches(4.44), Inches(0.51), fill=bg, line=C_LINE, line_w=0.6)
        _, tf = textbox(s, x0 + Inches(0.12), yy + Inches(0.05), Inches(2.1), Inches(0.24))
        para(tf, t, 10.5, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, x0 + Inches(0.12), yy + Inches(0.25), Inches(3.1), Inches(0.22))
        para(tf, d, 8.5, False, C_INK2, first=True, space_after=0)
        _, tf = textbox(s, x0 + Inches(3.3), yy + Inches(0.12), Inches(1.0), Inches(0.26))
        para(tf, v, 11, True, C_ORANGE, align=PP_ALIGN.RIGHT, first=True, space_after=0)
    rect(s, x0, Inches(6.28), Inches(4.44), Inches(0.5), fill=C_LIGHT)
    _, tf = textbox(s, x0 + Inches(0.14), Inches(6.38), Inches(4.16), Inches(0.32))
    para(tf, "清洗后 3,788,813 条 · 1,970 户 · 15,182 个物品", 11.5, True, C_DARK,
         first=True, space_after=0)
    footer(s)

    # ---------------- 9 EDA ----------------
    s = blank(prs)
    header(s, "04  数据清洗与探索", "探索性分析：时长、频道、时段与长尾", "09")
    picture_fit(s, "02_观看时长分布.png", Inches(0.62), Inches(1.74),
                Inches(6.0), Inches(2.24))
    picture_fit(s, "04_收视时段热力图.png", Inches(6.72), Inches(1.74),
                Inches(6.0), Inches(2.24))
    caption(s, Inches(0.62), Inches(4.04), Inches(6.0),
            "单次观看时长呈典型右偏长尾，中位数 2.7 分钟、P99 达 70 分钟")
    caption(s, Inches(6.72), Inches(4.04), Inches(6.0),
            "晚间 19–22 时为收视高峰，周末午间形成次高峰，与作息节律吻合")
    picture_fit(s, "06_物品长尾分布.png", Inches(0.62), Inches(4.38),
                Inches(6.0), Inches(2.24))
    picture_fit(s, "05_用户活跃与消费分层.png", Inches(6.72), Inches(4.38),
                Inches(6.0), Inches(2.24))
    caption(s, Inches(0.62), Inches(6.68), Inches(6.0),
            "15,182 个物品呈显著长尾，要求推荐同时具备个性化与长尾探索能力")
    caption(s, Inches(6.72), Inches(6.68), Inches(6.0),
            "活跃度与消费额分层结果，作为后续用户价值分层的输入")
    footer(s)

    # ---------------- 10 标签体系 ----------------
    s = blank(prs)
    header(s, "05  标签库与用户画像", "标签体系设计：MECE 的双标签库", "10")
    _, tf = textbox(s, Inches(0.62), Inches(1.78), Inches(6.0), Inches(0.32))
    para(tf, "产品标签库 · 三来源 × 三级结构", 15, True, C_DEEP, first=True, space_after=0)
    srcs = [
        ("A  播控分类", "点播（res_type=1）", "category_name 广电播控分类体系", C_PRIMARY),
        ("B  直播节目单", "直播（res_type=0）", "频道×星期×时段 → 栏目类型", C_ORANGE),
        ("C  频道兜底规则", "节目单未覆盖频道", "按频道名语义规则映射内容形态", C_AQUA),
    ]
    for i, (t, a, b, col) in enumerate(srcs):
        y = Inches(2.2) + Inches(0.78) * i
        rect(s, Inches(0.62), y, Inches(6.0), Inches(0.68), fill=C_LIGHT2, line=C_LINE)
        rect(s, Inches(0.62), y, Inches(0.05), Inches(0.68), fill=col)
        _, tf = textbox(s, Inches(0.86), y + Inches(0.08), Inches(2.1), Inches(0.26))
        para(tf, t, 12.5, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, Inches(2.9), y + Inches(0.08), Inches(2.0), Inches(0.26))
        para(tf, a, 11, True, col, first=True, space_after=0)
        _, tf = textbox(s, Inches(0.86), y + Inches(0.36), Inches(5.6), Inches(0.26))
        para(tf, b, 10.5, False, C_INK2, first=True, space_after=0)
    rect(s, Inches(0.62), Inches(4.6), Inches(6.0), Inches(1.28), fill=C_LIGHT,
         line=C_LINE)
    _, tf = textbox(s, Inches(0.86), Inches(4.74), Inches(5.56), Inches(1.0))
    para(tf, "为什么必须引入来源 C？", 13, True, C_DARK, first=True, space_after=5)
    para(tf, "节目单仅覆盖 50 个频道，而收视数据涉及 129 个直播频道，约 45% 的观看时长"
             "落在节目单之外。加入兜底规则后，内容形态未覆盖记录由 47.7% 降至 2.60%。",
         10.5, False, C_INK2, space_after=0, line=1.28)
    _, tf = textbox(s, Inches(6.94), Inches(1.78), Inches(5.8), Inches(0.32))
    para(tf, "客户标签库 · 四维度 36 字段", 15, True, C_DEEP, first=True, space_after=0)
    dims = [
        ("一、基本特征", "用户等级、主营模式、首次/最近观看日", C_PRIMARY),
        ("二、业务特征", "观看时长/天数/物品数、晚间与周末占比、订购产品数、月均消费、支付方式数", C_ORANGE),
        ("三、兴趣爱好", "首要/次要题材、兴趣标签、兴趣集中度、Top3 题材占比、主导频道及占比、三维偏好画像", C_AQUA),
        ("四、分层标签", "活跃分层、消费分层、兴趣集中度分层、题材广度分层、用户价值分层、价值得分", C_YELLOW),
    ]
    for i, (t, b, col) in enumerate(dims):
        y = Inches(2.16) + Inches(0.8) * i
        rect(s, Inches(6.94), y, Inches(5.78), Inches(0.72), fill=C_WHITE, line=C_LINE)
        rect(s, Inches(6.94), y, Inches(0.05), Inches(0.72), fill=col)
        _, tf = textbox(s, Inches(7.18), y + Inches(0.09), Inches(2.2), Inches(0.26))
        para(tf, t, 13, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, Inches(7.18), y + Inches(0.35), Inches(5.4), Inches(0.34))
        para(tf, b, 9.5, False, C_INK2, first=True, space_after=0, line=1.22)
    rect(s, Inches(6.94), Inches(5.44), Inches(5.78), Inches(1.44), fill=C_LIGHT,
         line=C_LINE)
    _, tf = textbox(s, Inches(7.18), Inches(5.58), Inches(5.34), Inches(1.18))
    para(tf, "分层阈值按分位数校准", 13, True, C_DARK, first=True, space_after=5)
    para(tf, "日均观看时长 P33/P50/P67 ≈ 442/556/730 分钟，据此设定三档；"
             "价值分层用“活跃度 60% + 消费额 40%”综合得分按 P45/P75 切分，"
             "保证各档均有足够区分度。",
         10.5, False, C_INK2, space_after=0, line=1.28)
    footer(s)

    # ---------------- 11 标签结果 ----------------
    s = blank(prs)
    header(s, "05  标签库与用户画像", "标签结果：内容形态与用户分层", "11")
    picture_fit(s, "07_产品标签分布.png", Inches(0.62), Inches(1.74),
                Inches(6.0), Inches(2.24))
    picture_fit(s, "08_客户标签分层.png", Inches(6.72), Inches(1.74),
                Inches(6.0), Inches(2.24))
    caption(s, Inches(0.62), Inches(4.04), Inches(6.0),
            "产品标签：12 类内容形态、49 类题材，电视剧与新闻占据主要时长")
    caption(s, Inches(6.72), Inches(4.04), Inches(6.0),
            "客户标签：四个维度分层分布均衡，可直接用于运营分群")
    picture_fit(s, "09_兴趣题材价值矩阵.png", Inches(0.62), Inches(4.38),
                Inches(6.0), Inches(2.24))
    picture_fit(s, "10_内容形态观看时长.png", Inches(6.72), Inches(4.38),
                Inches(6.0), Inches(2.24))
    caption(s, Inches(0.62), Inches(6.68), Inches(6.0),
            "首要兴趣题材与用户价值分层的交叉分布，揭示不同客群的偏好分野")
    caption(s, Inches(6.72), Inches(6.68), Inches(6.0),
            "不同首选内容形态用户的观看时长分布差异明显")
    footer(s)

    # ---------------- 12 用户画像 ----------------
    s = blank(prs)
    header(s, "05  标签库与用户画像", "用户画像构建与样例解读", "12")
    _, tf = textbox(s, Inches(0.62), Inches(1.76), Inches(12.1), Inches(0.32))
    para(tf, "三段式画像结构（以家庭/用户为单位）", 15, True, C_DEEP, first=True, space_after=0)
    segs = [
        ("概览段", "等级、价值分层、活跃与消费、主营模式、观看规模与时段偏好", C_PRIMARY),
        ("兴趣段", "题材画像（Top6）、形态画像（Top4）、频道画像（Top6）、内容清单（Top10）", C_ORANGE),
        ("摘要段", "自然语言画像描述 + 推荐候选池，直接供推荐模块消费", C_AQUA),
    ]
    for i, (t, b, col) in enumerate(segs):
        x = Inches(0.62) + Inches(4.12) * i
        rect(s, x, Inches(2.18), Inches(3.85), Inches(0.92), fill=C_WHITE, line=C_LINE)
        rect(s, x, Inches(2.18), Inches(3.85), Inches(0.05), fill=col)
        _, tf = textbox(s, x + Inches(0.22), Inches(2.36), Inches(3.4), Inches(0.28))
        para(tf, t, 14, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, x + Inches(0.22), Inches(2.68), Inches(3.4), Inches(0.36))
        para(tf, b, 10.5, False, C_INK2, first=True, space_after=0, line=1.25)
    _, tf = textbox(s, Inches(0.62), Inches(3.28), Inches(12.1), Inches(0.32))
    para(tf, "画像样例与业务解读", 15, True, C_DEEP, first=True, space_after=0)
    samples = [
        ("16804459546", "高价值", "以电视剧为主，偏好其他剧(28%)、剧场(18%)；主导频道中央5台(13%)；月均消费 63.0 元；观看 830 个不同内容",
         "优先推送新上热播剧集与体育赛事，推荐剧集类增值包", C_PRIMARY),
        ("16804496198", "中价值", "以新闻为主，偏好其他剧(29%)、国际(19%)；主导频道中央4台(21%)；月均消费 26.8 元；观看 697 个不同内容",
         "推送时政要闻与纪实内容，用新闻类包提升付费转化", C_ORANGE),
        ("16805573431", "中价值", "以体育为主，偏好体育赛事(24%)、体育(18%)；主导频道中央5台(17%)；月均消费 26.8 元；观看 735 个不同内容",
         "推荐赛事包、竞猜类增值服务及体育频道组合", C_AQUA),
    ]
    for i, (uid, tier, desc, sug, col) in enumerate(samples):
        y = Inches(3.7) + Inches(1.02) * i
        rect(s, Inches(0.62), y, Inches(12.1), Inches(0.92), fill=C_LIGHT2, line=C_LINE)
        rect(s, Inches(0.62), y, Inches(0.05), Inches(0.92), fill=col)
        _, tf = textbox(s, Inches(0.86), y + Inches(0.1), Inches(1.5), Inches(0.26))
        para(tf, uid, 11, True, C_DEEP, first=True, space_after=0)
        rect(s, Inches(0.86), y + Inches(0.42), Inches(0.72), Inches(0.26), fill=col)
        _, tf = textbox(s, Inches(0.86), y + Inches(0.44), Inches(0.72), Inches(0.24))
        para(tf, tier, 9.5, True, C_WHITE, align=PP_ALIGN.CENTER, first=True, space_after=0)
        _, tf = textbox(s, Inches(2.5), y + Inches(0.1), Inches(6.3), Inches(0.76),
                        anchor=MSO_ANCHOR.MIDDLE)
        para(tf, desc, 10.5, False, C_INK, first=True, space_after=0, line=1.28)
        _, tf = textbox(s, Inches(9.0), y + Inches(0.1), Inches(3.6), Inches(0.76),
                        anchor=MSO_ANCHOR.MIDDLE)
        para(tf, "运营建议：" + sug, 10.5, False, col, first=True, space_after=0, line=1.28)
    footer(s)

    # ---------------- 13 IUF 寻优 ----------------
    s = blank(prs)
    header(s, "06  推荐算法与评估", "关键工程决策：IUF 惩罚与参数寻优", "13")
    card(s, Inches(0.62), Inches(1.82), Inches(5.9), Inches(1.95),
         "问题：推荐被全局热门物品垄断",
         "纯余弦 ItemCF 的相似度会被高流行度物品支配，导致推荐结果高度集中："
         "唯一推荐物品仅 200 个，绝大多数用户收到几乎相同的清单，"
         "个性化与内容库长尾探索能力严重不足。",
         C_ORANGE, "现象")
    card(s, Inches(6.82), Inches(1.82), Inches(5.9), Inches(1.95),
         "方案：引入 IUF 惩罚",
         "在余弦相似度上乘以 IUF 权重：\n"
         "sim*(i,j) = sim(i,j) · iuf(i)^α · iuf(j)^α，iuf(i) = N / |Uᵢ|\n"
         "其中 N 为物品总数、|Uᵢ| 为观看过物品 i 的用户数，"
         "高流行度物品因此被系统性降权。",
         C_PRIMARY, "对策")
    _, tf = textbox(s, Inches(0.62), Inches(3.86), Inches(12.1), Inches(0.32))
    para(tf, "α 的离线寻优结果（时间切分，K=10）", 15, True, C_DEEP, first=True, space_after=0)
    data = [
        ("α = 0.0", "0.3773", "0.4012", "0.9587", "200", False),
        ("α = 0.1", "0.3804", "0.4001", "0.9643", "296", False),
        ("α = 0.2", "0.3749", "0.3894", "0.9556", "564", True),
        ("α = 0.3", "0.3175", "0.3265", "0.9057", "1,089", False),
        ("α = 0.4", "0.1184", "0.1178", "0.5936", "1,352", False),
    ]
    x0, y0 = Inches(0.62), Inches(4.26)
    cols = [Inches(1.7), Inches(1.95), Inches(1.95), Inches(1.9), Inches(1.9)]
    heads = ["IUF 惩罚指数 α", "Precision@10", "NDCG@10", "命中率", "唯一推荐物品数"]
    cx = x0
    for w, h in zip(cols, heads):
        rect(s, cx, y0, w, Inches(0.42), fill=C_DARK)
        _, tf = textbox(s, cx + Inches(0.1), y0 + Inches(0.1), w - Inches(0.2), Inches(0.26))
        para(tf, h, 11.5, True, C_WHITE, align=PP_ALIGN.CENTER, first=True, space_after=0)
        cx += w
    for i, row in enumerate(data):
        yy = y0 + Inches(0.42) + Inches(0.42) * i
        best = row[5]
        bg = C_LIGHT if best else (C_LIGHT2 if i % 2 == 0 else C_WHITE)
        cx = x0
        for j, (w, v) in enumerate(zip(cols, row[:5])):
            rect(s, cx, yy, w, Inches(0.42), fill=bg, line=C_LINE, line_w=0.6)
            _, tf = textbox(s, cx + Inches(0.1), yy + Inches(0.08), w - Inches(0.2),
                            Inches(0.28))
            para(tf, v, 11.5, best, C_PRIMARY if best else C_INK,
                 align=PP_ALIGN.CENTER, first=True, space_after=0)
            cx += w
    rect(s, Inches(10.62), Inches(4.26), Inches(2.1), Inches(2.5), fill=C_DARK)
    _, tf = textbox(s, Inches(10.74), Inches(4.5), Inches(1.86), Inches(2.1))
    para(tf, "选定", 12, True, RGBColor(0x8F, 0xC0, 0xF5), align=PP_ALIGN.CENTER,
         first=True, space_after=6)
    para(tf, "α = 0.2", 22, True, C_WHITE, align=PP_ALIGN.CENTER, space_after=10)
    para(tf, "准确率仅降 2.9%", 11, False,
         RGBColor(0xC9, 0xDC, 0xF0), align=PP_ALIGN.CENTER, space_after=3, line=1.3)
    para(tf, "多样性提升 2.8 倍", 11, False,
         RGBColor(0xC9, 0xDC, 0xF0), align=PP_ALIGN.CENTER, space_after=0, line=1.3)
    footer(s)

    # ---------------- 14 评估结果 ----------------
    s = blank(prs)
    header(s, "06  推荐算法与评估", "离线评估：ItemCF 显著优于全部基线", "14")
    picture_fit(s, "14_算法评估对比.png", Inches(0.62), Inches(1.9),
                Inches(8.35), Inches(3.3))
    caption(s, Inches(0.62), Inches(5.42), Inches(8.35),
            "评估设置：2018-05-26 时间切分；测试集剔除训练期已看物品；"
            "评估用户 1,961 户（测试期有新行为且训练期物品数 ≥ 5）")
    stats = [
        ("0.3749", "ItemCF Precision@10", C_PRIMARY),
        ("28.6×", "相对随机基线的提升", C_ORANGE),
        ("0.9556", "Top-10 命中率", C_AQUA),
        ("564", "ItemCF 唯一推荐物品数", C_YELLOW),
    ]
    for i, (v, l, col) in enumerate(stats):
        stat(s, Inches(9.32), Inches(1.9) + Inches(1.16) * i, Inches(3.4),
             Inches(1.0), v, l, col)
    rect(s, Inches(9.32), Inches(6.54), Inches(3.4), Inches(0.42), fill=C_LIGHT)
    _, tf = textbox(s, Inches(9.46), Inches(6.62), Inches(3.12), Inches(0.28))
    para(tf, "95% 以上用户能命中真实新观看内容", 10.5, True, C_DARK, first=True,
         space_after=0)
    footer(s)

    # ---------------- 15 融合策略与结果分析 ----------------
    s = blank(prs)
    header(s, "06  推荐算法与评估", "三路召回融合与推荐结果分析", "15")
    card(s, Inches(0.62), Inches(1.82), Inches(6.0), Inches(1.72),
         "融合策略",
         "各路召回得分先按最大值归一化，再加权求和：\n"
         "score = 1.00 × ItemCF + 0.45 × Tag-Based + 0.20 × 热度\n"
         "同分按召回顺序稳定排序，保证结果可复现。",
         C_PRIMARY, "策略")
    card(s, Inches(6.86), Inches(1.82), Inches(5.86), Inches(1.72),
         "为什么这样配比",
         "ItemCF 精度最高，权重 1.0 作主力通道；Tag-Based 覆盖最广但准确率低，"
         "权重 0.45 作补充通道，服务长尾内容与冷启动；热度兜底权重 0.20，"
         "仅用于填补空白位，避免过度暴露头部内容。",
         C_AQUA, " rationale")
    picture_fit(s, "15_推荐覆盖率与集中度.png", Inches(0.62), Inches(3.66),
                Inches(6.0), Inches(2.6))
    picture_fit(s, "16_分层推荐多样性.png", Inches(6.72), Inches(3.66),
                Inches(6.0), Inches(2.6))
    caption(s, Inches(0.62), Inches(6.34), Inches(6.0),
            "1,970 户全部获得 10 条推荐，Top15 物品集中度可控")
    caption(s, Inches(6.72), Inches(6.34), Inches(6.0),
            "不同价值分层用户获得的内容形态分布存在明显差异，体现个性化")
    footer(s)

    # ---------------- 16 推荐样例 ----------------
    s = blank(prs)
    header(s, "06  推荐算法与评估", "推荐样例与可解释性", "16")
    _, tf = textbox(s, Inches(0.62), Inches(1.76), Inches(12.1), Inches(0.32))
    para(tf, "每条推荐都附带业务可读的解释，由四条规则组合生成："
             "命中兴趣题材 / 契合偏好形态 / 属于近期热门 / 来自常看频道",
         13, False, C_INK, first=True, space_after=0)
    samples = [
        ("16801274792", "3", "汤尤杯羽毛球赛尤伯杯1/4决赛", "体育",
         "命中你的兴趣题材「体育」；近期热门内容；来自你常看的频道「中央5台-高清」", C_PRIMARY),
        ("16801274792", "5", "超级小熊布迷1", "动画",
         "命中你的兴趣题材「动画片」；近期热门内容", C_ORANGE),
        ("16801286713", "1", "汤尤杯羽毛球赛汤姆斯杯半决赛", "体育",
         "命中你的兴趣题材「体育」；来自你常看的频道「中央5台-高清」", C_AQUA),
        ("16801286713", "4", "经典 Hollywood 剧场·黄金时段剧集", "电视剧",
         "契合你偏好的「电视剧」形态；近期热门内容", C_YELLOW),
        ("16805573431", "2", "广东体育赛事精编集锦", "体育",
         "命中你的兴趣题材「体育」；来自你常看的频道「广东体育-高清」", C_PRIMARY),
        ("16804496198", "7", "广视新闻·晚间特别报道", "新闻",
         "命中你的兴趣题材「新闻」；契合你偏好的「新闻」形态", C_ORANGE),
    ]
    x0, y0 = Inches(0.62), Inches(2.28)
    cols = [Inches(1.9), Inches(0.62), Inches(4.1), Inches(1.1), Inches(4.38)]
    heads = ["用户", "排名", "推荐内容", "形态", "推荐理由"]
    cx = x0
    for w, h in zip(cols, heads):
        rect(s, cx, y0, w, Inches(0.42), fill=C_DARK)
        _, tf = textbox(s, cx + Inches(0.1), y0 + Inches(0.1), w - Inches(0.2), Inches(0.26))
        para(tf, h, 11.5, True, C_WHITE, align=PP_ALIGN.CENTER, first=True, space_after=0)
        cx += w
    for i, (uid, rk, item, shape, why, col) in enumerate(samples):
        yy = y0 + Inches(0.42) + Inches(0.66) * i
        bg = C_LIGHT2 if i % 2 == 0 else C_WHITE
        cx = x0
        for j, (w, v) in enumerate(zip(cols, [uid, rk, item, shape, why])):
            rect(s, cx, yy, w, Inches(0.66), fill=bg, line=C_LINE, line_w=0.6)
            _, tf = textbox(s, cx + Inches(0.1), yy + Inches(0.1), w - Inches(0.2),
                            Inches(0.46), anchor=MSO_ANCHOR.MIDDLE)
            para(tf, v, 10.5 if j == 4 else 11, j == 2, col if j == 3 else C_INK,
                 first=True, space_after=0, line=1.25)
            cx += w
    footer(s)

    # ---------------- 17 难点与应对 ----------------
    s = blank(prs)
    header(s, "07  难点、结论与展望", "项目难点与应对措施", "17")
    diffs = [
        ("01", "时长量级异常", "duration 达百万量级", "与 (end−origin) 交叉验证，确认单位为毫秒并换算，一致率 99.99%", C_PRIMARY),
        ("02", "重复收视难辨真伪", "同一时段多标题", "验证组内时长相同、跨用户主节目 100% 一致，先归并再去重", C_ORANGE),
        ("03", "直播内容难归类", "节目单仅覆盖 45% 时长", "增设频道级兜底规则，未覆盖记录降至 2.60%", C_AQUA),
        ("04", "点播记录被误删", "station_name 为空", "识别为点播无固定频道特性，归入虚拟频道而非丢弃，保全 54,320 条", C_YELLOW),
        ("05", "推荐被热门垄断", "唯一推荐物品仅 200 个", "引入 IUF 惩罚并寻优 α=0.2，多样性提升 2.8 倍", C_PRIMARY),
        ("06", "分层阈值主观", "“重度活跃”覆盖 100% 用户", "按分位数重新校准，价值分层改用综合得分分位切分", C_ORANGE),
        ("07", "标签与内容混淆", "两个 Score 互相污染", "分离内容标签与导演/演员标签，采用加权标签相似度", C_AQUA),
    ]
    for i, (no, t, sym, act, col) in enumerate(diffs):
        y = Inches(1.84) + Inches(0.71) * i
        rect(s, Inches(0.62), y, Inches(12.1), Inches(0.64), fill=C_WHITE, line=C_LINE)
        rect(s, Inches(0.62), y, Inches(0.05), Inches(0.64), fill=col)
        rect(s, Inches(0.82), y + Inches(0.14), Inches(0.36), Inches(0.36), fill=col)
        _, tf = textbox(s, Inches(0.82), y + Inches(0.19), Inches(0.36), Inches(0.28))
        para(tf, no, 10.5, True, C_WHITE, align=PP_ALIGN.CENTER, first=True, space_after=0)
        _, tf = textbox(s, Inches(1.34), y + Inches(0.18), Inches(2.1), Inches(0.3))
        para(tf, t, 12, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, Inches(3.5), y + Inches(0.18), Inches(2.7), Inches(0.3))
        para(tf, sym, 11, False, C_ORANGE, first=True, space_after=0)
        _, tf = textbox(s, Inches(6.3), y + Inches(0.16), Inches(6.3), Inches(0.36),
                        anchor=MSO_ANCHOR.MIDDLE)
        para(tf, act, 11, False, C_INK, first=True, space_after=0, line=1.25)
    footer(s)

    # ---------------- 18 结论 ----------------
    s = blank(prs)
    header(s, "07  难点、结论与展望", "项目结论", "18")
    concl = [
        ("完整链路已贯通", "7 张表清洗后保留 89.22% 有效记录，建立 15,182 个物品的产品标签库、"
         "1,970 户用户的 36 字段客户标签库与结构化用户画像。", C_PRIMARY),
        ("识别并修复两个数据陷阱", "“时长单位为毫秒”与“EPG 关联冗余”若不处理会系统性污染"
         "全部时长类标签与共现矩阵——数据理解环节的投入不可替代。", C_ORANGE),
        ("ItemCF 显著优于全部基线", "Precision@10 = 0.3749（随机基线的 28.6 倍），"
         "命中率 0.9556，证明“用户-物品共现”是刻画广电偏好的有效信号。", C_AQUA),
        ("IUF 抑制马太效应", "准确率仅降 2.9% 的前提下，唯一推荐物品数提升 2.8 倍，"
         "有效缓解推荐结果向头部内容集中。", C_YELLOW),
        ("标签推荐作补充通道", "准确率不及协同过滤但覆盖最广，在融合方案中兼顾个性化与长尾探索。",
         C_PRIMARY),
    ]
    for i, (t, b, col) in enumerate(concl):
        y = Inches(1.84) + Inches(0.93) * i
        rect(s, Inches(0.62), y, Inches(8.0), Inches(0.83), fill=C_WHITE, line=C_LINE)
        rect(s, Inches(0.62), y, Inches(0.05), Inches(0.83), fill=col)
        _, tf = textbox(s, Inches(0.9), y + Inches(0.12), Inches(7.5), Inches(0.28))
        para(tf, t, 13.5, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, Inches(0.9), y + Inches(0.42), Inches(7.5), Inches(0.36))
        para(tf, b, 10.5, False, C_INK2, first=True, space_after=0, line=1.26)
    _, tf = textbox(s, Inches(8.92), Inches(1.84), Inches(3.8), Inches(0.32))
    para(tf, "业务价值", 15, True, C_DEEP, first=True, space_after=0)
    vals = [
        ("分群运营", "价值分层与题材偏好直接用于目标人群圈选与内容编排", C_PRIMARY),
        ("提升转化", "对偏好明确的高价值用户定向推荐相关增值包", C_ORANGE),
        ("降低成本", "热度兜底为冷启动用户自动填充推荐位，无需人工干预", C_AQUA),
    ]
    for i, (t, b, col) in enumerate(vals):
        y = Inches(2.26) + Inches(1.12) * i
        rect(s, Inches(8.92), y, Inches(3.8), Inches(1.0), fill=C_LIGHT2, line=C_LINE)
        rect(s, Inches(8.92), y, Inches(3.8), Inches(0.05), fill=col)
        _, tf = textbox(s, Inches(9.14), y + Inches(0.18), Inches(3.4), Inches(0.28))
        para(tf, t, 13, True, C_DEEP, first=True, space_after=0)
        _, tf = textbox(s, Inches(9.14), y + Inches(0.5), Inches(3.4), Inches(0.44))
        para(tf, b, 10.5, False, C_INK2, first=True, space_after=0, line=1.28)
    rect(s, Inches(0.62), Inches(6.02), Inches(8.0), Inches(0.78), fill=C_LIGHT,
         line=C_LINE)
    _, tf = textbox(s, Inches(0.9), Inches(6.16), Inches(7.5), Inches(0.52))
    para(tf, "数据隐私说明：全部分析在本地完成，数据未上传任何外部服务；"
             "输出结果按用户聚合统计，不含可直接定位到个人的明细。",
         10.5, False, C_INK2, first=True, space_after=0, line=1.3)
    footer(s)

    # ---------------- 19 局限与展望 ----------------
    s = blank(prs)
    header(s, "07  难点、结论与展望", "局限性与后续展望", "19")
    _, tf = textbox(s, Inches(0.62), Inches(1.8), Inches(5.9), Inches(0.34))
    para(tf, "当前局限", 16, True, C_DEEP, first=True, space_after=0)
    bullets(s, Inches(0.62), Inches(2.24), Inches(5.9), Inches(4.3), [
        "行为稀疏与马太效应影响协同过滤效果，冷启动用户仍需热度策略过渡",
        "数据观测窗口仅约 1 个月（2018-05 至 2018-06），跨季节偏好漂移未纳入建模",
        "节目单标签粒度为“栏目类型”，细粒度题材（导演、演员、情绪）需外部内容元数据补充",
        "评估采用时间切分，未做 A/B 实验，线上转化效果有待实测验证",
        "推荐结果供运营分析与教学研究参考，正式营销触达应结合业务与合规规则审核",
    ], size=13, gap=13)
    _, tf = textbox(s, Inches(6.86), Inches(1.8), Inches(5.86), Inches(0.34))
    para(tf, "后续展望", 16, True, C_DEEP, first=True, space_after=0)
    bullets(s, Inches(6.86), Inches(2.24), Inches(5.86), Inches(4.3), [
        "引入矩阵分解（ALS / BPR）缓解稀疏问题，与 ItemCF 组成混合模型",
        "引入上下文特征（时段、渠道、终端）构建更细粒度的兴趣模型",
        "将订购与支付行为作为显式反馈纳入多目标优化",
        "搭建推荐服务接口，实现画像实时更新与推荐结果在线下发",
    ], size=13, gap=15)
    rect(s, Inches(6.86), Inches(4.98), Inches(5.86), Inches(1.6), fill=C_LIGHT,
         line=C_LINE)
    _, tf = textbox(s, Inches(7.1), Inches(5.16), Inches(5.4), Inches(1.3))
    para(tf, "一键复现", 13.5, True, C_DARK, first=True, space_after=5)
    para(tf, "cd <项目根目录>\npython3 code/run_all.py", 12, True, C_PRIMARY,
         space_after=5, line=1.3)
    para(tf, "依次执行清洗、标签、画像、推荐四个阶段，约 3–5 分钟；"
             "所有参数集中在 code/common.py，随机种子固定为 42。",
         10.5, False, C_INK2, space_after=0, line=1.3)
    footer(s)

    # ---------------- 20 交付物与致谢 ----------------
    s = blank(prs)
    rect(s, 0, 0, W, H, fill=C_DEEP)
    rect(s, 0, 0, Inches(0.16), H, fill=C_PRIMARY)
    for i, (col, sz) in enumerate([(C_PRIMARY, 1.9), (C_ORANGE, 1.3), (C_AQUA, 0.85)]):
        rect(s, W - Inches(2.5) + Inches(0.42 * i), Inches(5.3),
             Inches(sz), Inches(sz), fill=col)
    _, tf = textbox(s, Inches(1.15), Inches(0.72), Inches(10.5), Inches(0.5))
    para(tf, "交付物清单", 26, True, C_WHITE, first=True, space_after=0)
    rect(s, Inches(1.15), Inches(1.36), Inches(1.3), Inches(0.04), fill=C_PRIMARY)
    deliverables = [
        ("分析建模 Notebook", "分析建模/分析建模_用户电影偏好挖掘与推荐.ipynb（已完整执行验证）"),
        ("项目报告", "文档/项目报告_用户电影偏好挖掘与推荐.docx + .pdf（22 页）"),
        ("项目汇报 PPT", "文档/项目汇报_用户电影偏好挖掘与推荐.pptx + .pdf（20 页）"),
        ("小组汇报稿", "文档/小组汇报稿_用户电影偏好挖掘与推荐.docx + .pdf（4 人分工与逐页讲稿）"),
        ("项目说明", "文档/项目说明_参数与复现指南.md"),
        ("分析代码", "code/（common.py + 4 个阶段脚本 + 文档构建脚本）"),
        ("图表与数据", "输出/图表/（17 张）、输出/表格/（13 张表 + 3 份日志）、输出/数据源/"),
    ]
    for i, (k, v) in enumerate(deliverables):
        y = Inches(1.72) + Inches(0.5) * i
        _, tf = textbox(s, Inches(1.15), y, Inches(2.5), Inches(0.32))
        para(tf, k, 13, True, RGBColor(0x8F, 0xC0, 0xF5), first=True, space_after=0)
        _, tf = textbox(s, Inches(3.8), y + Inches(0.02), Inches(8.3), Inches(0.32))
        para(tf, v, 12, False, RGBColor(0xE4, 0xEC, 0xF7), first=True, space_after=0)
    rect(s, Inches(1.15), Inches(5.42), Inches(11.0), Inches(0.014),
         fill=RGBColor(0x2C, 0x45, 0x68))
    _, tf = textbox(s, Inches(1.15), Inches(5.66), Inches(11.0), Inches(0.5))
    para(tf, "感谢聆听 · 敬请指正", 24, True, C_WHITE, first=True, space_after=0)
    _, tf = textbox(s, Inches(1.15), Inches(6.42), Inches(11.0), Inches(0.6))
    para(tf, "小组成员：" + MEMBERS, 12.5, False, RGBColor(0xC9, 0xDC, 0xF0),
         first=True, space_after=4)
    para(tf, "商务智能综合实训 · 项目实战　|　《用户电影偏好挖掘与推荐研究项目任务书 V1.0.0》",
         11, False, RGBColor(0x8F, 0xC0, 0xF5), space_after=0)

    out = os.path.join(DOC_DIR, "项目汇报_用户电影偏好挖掘与推荐.pptx")
    prs.save(out)
    return out


if __name__ == "__main__":
    path = build()
    print(f"PPT 已生成：{path}")
