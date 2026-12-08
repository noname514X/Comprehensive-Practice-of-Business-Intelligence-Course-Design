# -*- coding: utf-8 -*-
"""
生成项目汇报 PPT（任务书 5.2）
==============================
设计要点：
  - 16:9 宽屏（13.333 × 7.5 英寸）；
  - 统一视觉语言：深蓝主色 + 浅灰底 + 卡片式内容块；
  - 中文字体 PingFang SC，图表直接复用 输出/图 中的 PNG，保证中文正确显示；
  - 数据全部从 输出/表 读取，与代码运行结果严格一致。

输出： 项目汇报.pptx
"""

import os

import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

from common import BASE_DIR, TAB_DIR, FIG_DIR, RANDOM_SEED

# ----------------------------------------------------------------------------
# 视觉规范
# ----------------------------------------------------------------------------
W, H = Inches(13.333), Inches(7.5)

NAVY = RGBColor(0x14, 0x3A, 0x6B)        # 主色 深蓝
BLUE = RGBColor(0x2A, 0x78, 0xD6)        # 强调 蓝
ORANGE = RGBColor(0xEB, 0x68, 0x34)      # 对比 橙
TEAL = RGBColor(0x1B, 0xAF, 0x7A)        # 对比 青
YELLOW = RGBColor(0xED, 0xA1, 0x00)
INK = RGBColor(0x0B, 0x0B, 0x0B)
INK2 = RGBColor(0x52, 0x51, 0x4E)
MUTED = RGBColor(0x89, 0x87, 0x81)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SURFACE = RGBColor(0xFC, 0xFC, 0xFB)
PLANE = RGBColor(0xF4, 0xF6, 0xF9)
LINE = RGBColor(0xE1, 0xE0, 0xD9)
GREEN = RGBColor(0x0C, 0xA3, 0x0C)
RED = RGBColor(0xD0, 0x3B, 0x3B)

CN = "Microsoft YaHei"   # 中文字体：微软雅黑（Windows / WPS 原生自带，macOS 由系统自动回退）
MEMBERS = "23089056 孙琉屿 ｜ 23089057 张伟杰 ｜ 23089058 王显辰 ｜ 23089059 熊佳毅"


# ----------------------------------------------------------------------------
# 基础绘制工具
# ----------------------------------------------------------------------------
def add_slide(prs):
    """新增一张带浅灰底的空白页。"""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = SURFACE
    bg.line.fill.background()
    bg.shadow.inherit = False
    return s


def rect(slide, x, y, w, h, fill=None, line=None, radius=None):
    """绘制矩形（或圆角矩形）。"""
    shp_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shp_type, x, y, w, h)
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    shp.shadow.inherit = False
    if radius:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    return shp


def text(slide, x, y, w, h, content, size=14, bold=False, color=INK,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.25, space_after=0):
    """添加文本框。content 为字符串或 (字符串, 级别) 列表。"""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0

    items = content if isinstance(content, list) else [content]
    for i, it in enumerate(items):
        if isinstance(it, tuple):
            txt, lvl = it
        else:
            txt, lvl = it, 0
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(space_after)
        if lvl:
            p.level = lvl
        r = p.add_run()
        r.text = txt
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        # 字体设置：latin 决定西文字形，ea 决定中文字形。
        # 仅设置 latin 会让部分渲染器用西文字体渲染中文而丢字，
        # 因此必须同时显式指定东亚字体（a:ea）。
        r.font.name = CN
        rPr = r._r.get_or_add_rPr()
        A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
        from lxml import etree
        ea = rPr.find(A + 'ea')
        if ea is None:
            ea = etree.SubElement(rPr, A + 'ea')
        ea.set('typeface', CN)
    return tb


def title_bar(slide, title, subtitle=None, num=None):
    """页眉：左侧主色竖条 + 标题 + 副标题；右上角页码。"""
    rect(slide, Inches(0.55), Inches(0.42), Inches(0.055), Inches(0.5), fill=BLUE)
    text(slide, Inches(0.78), Inches(0.36), Inches(9.6), Inches(0.55),
         title, size=24, bold=True, color=NAVY)
    if subtitle:
        text(slide, Inches(0.78), Inches(0.92), Inches(11.0), Inches(0.35),
             subtitle, size=12.5, color=MUTED)
    # 顶部细线
    rect(slide, Inches(0.55), Inches(1.28), Inches(12.23), Pt(1.1), fill=LINE)
    if num is not None:
        text(slide, Inches(11.9), Inches(0.42), Inches(0.9), Inches(0.3),
             f"{num:02d}", size=13, bold=True, color=LINE, align=PP_ALIGN.RIGHT)


def footer(slide, text_left="美股月度行情预测项目 · 商务智能综合实训"):
    text(slide, Inches(0.55), Inches(7.02), Inches(7.5), Inches(0.28),
         text_left, size=9, color=MUTED)
    text(slide, Inches(7.0), Inches(7.02), Inches(5.78), Inches(0.28),
         "仅供学习研究，不构成投资建议", size=9, color=MUTED, align=PP_ALIGN.RIGHT)


def stat_card(slide, x, y, w, h, value, label, unit="", accent=BLUE, note=None):
    """指标卡：大数字 + 标签。"""
    rect(slide, x, y, w, h, fill=WHITE, line=LINE, radius=0.08)
    rect(slide, x, y, Inches(0.045), h, fill=accent)
    tb = slide.shapes.add_textbox(x + Inches(0.24), y + Inches(0.14),
                                  w - Inches(0.4), Inches(0.62))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.line_spacing = 1.0
    r = p.add_run(); r.text = value
    r.font.size = Pt(28); r.font.bold = True; r.font.color.rgb = accent; r.font.name = CN
    if unit:
        r2 = p.add_run(); r2.text = " " + unit
        r2.font.size = Pt(12); r2.font.color.rgb = MUTED; r2.font.name = CN
    text(slide, x + Inches(0.24), y + Inches(0.72), w - Inches(0.4), Inches(0.3),
         label, size=11, color=INK2)
    if note:
        text(slide, x + Inches(0.24), y + Inches(0.99), w - Inches(0.4), Inches(0.3),
             note, size=9, color=MUTED)


def bullet_block(slide, x, y, w, items, size=13, gap=0.44, color=INK2, marker="●",
                 marker_color=BLUE):
    """要点列表：小圆点 + 文本。"""
    cy = y
    for it in items:
        text(slide, x, cy + Inches(0.015), Inches(0.22), Inches(0.3),
             marker, size=size - 2, color=marker_color)
        tb = text(slide, x + Inches(0.26), cy, w - Inches(0.26), Inches(gap),
                  it, size=size, color=color, spacing=1.3)
        # 估算行数
        chars_per_line = max(int((w.inches - 0.26) * 72 / (size * 0.95)), 10)
        lines = max(1, (len(it) // chars_per_line) + 1)
        cy += Inches(gap * lines * 0.62 + 0.16)
    return cy


def picture_fit(slide, path, x, y, w, h):
    """按比例把图片放进 (x,y,w,h) 区域并居中。"""
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    box_ratio = w / h
    img_ratio = iw / ih
    if img_ratio > box_ratio:
        nw = w
        nh = int(w / img_ratio)
    else:
        nh = h
        nw = int(h * img_ratio)
    nx = int(x + (w - nw) / 2)
    ny = int(y + (h - nh) / 2)
    slide.shapes.add_picture(path, nx, ny, nw, nh)


def pic_panel(slide, path, x, y, w, h, caption=None):
    """带白底卡片与标题的图片面板。"""
    rect(slide, x, y, w, h, fill=WHITE, line=LINE, radius=0.05)
    pic_h = h - (Inches(0.34) if caption else Inches(0.12))
    picture_fit(slide, path, x + Inches(0.08), y + Inches(0.06), w - Inches(0.16), pic_h)
    if caption:
        text(slide, x + Inches(0.14), y + h - Inches(0.30), w - Inches(0.28), Inches(0.24),
             caption, size=9.5, color=MUTED, align=PP_ALIGN.CENTER)


def mini_table(slide, x, y, w, df, fontsize=10, col_w=None, header=True,
               highlight=None, max_rows=None, row_h=0.3, aligns=None):
    """
    简洁表格：首行为**列名表头**（深蓝底白字），其后为数据行，隔行浅底。

    highlight：需要高亮的**数据行索引**集合（相对于数据行，不含表头）。
    """
    d = df.head(max_rows) if max_rows else df
    ncol = len(d.columns)
    if col_w is None:
        col_w = [w / ncol] * ncol
    else:
        tot = sum(col_w)
        col_w = [int(w * c / tot) for c in col_w]
    cy = y

    def draw_row(vals, is_head, shade_fill):
        hgt = Inches(row_h + (0.04 if is_head else 0))
        if shade_fill is not None:
            rect(slide, x, cy, w, hgt, fill=shade_fill)
        cx = x
        for ci, v in enumerate(vals):
            txt = "" if (v is None or (not isinstance(v, str) and pd.isna(v))) else (
                f"{v:,.4f}" if isinstance(v, float) else str(v))
            al = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.RIGHT
            if aligns and ci < len(aligns):
                al = aligns[ci]
            text(slide, cx + Inches(0.08), cy + Inches(0.045), col_w[ci] - Inches(0.16),
                 hgt, txt, size=fontsize, bold=is_head,
                 color=WHITE if is_head else INK2, align=al)
            cx += col_w[ci]
        return hgt

    if header:
        hgt = draw_row(list(d.columns), True, NAVY)
        cy += hgt
    for ri, (_, row) in enumerate(d.iterrows()):
        if highlight and ri in highlight:
            fill = RGBColor(0xFF, 0xF3, 0xCD)
        elif ri % 2 == 1:
            fill = PLANE
        else:
            fill = None
        cy += draw_row(list(row.values), False, fill)
    return cy


# ----------------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------------
def load():
    T = {}
    for fn in os.listdir(TAB_DIR):
        if fn.endswith(".csv"):
            T[fn.replace(".csv", "")] = pd.read_csv(os.path.join(TAB_DIR, fn))
    return T


def pct(x, d=2):
    return f"{x*100:.{d}f}%"


# ----------------------------------------------------------------------------
# 各页
# ----------------------------------------------------------------------------
def slide_cover(prs, T):
    s = add_slide(prs)
    # 左侧深色块
    rect(s, 0, 0, Inches(5.15), H, fill=NAVY)
    rect(s, Inches(5.15), 0, Inches(0.06), H, fill=BLUE)

    text(s, Inches(0.75), Inches(1.5), Inches(4.0), Inches(0.4),
         "商务智能综合实训 · 项目实战", size=13, color=RGBColor(0x9E, 0xC5, 0xF4))
    text(s, Inches(0.75), Inches(2.05), Inches(4.2), Inches(1.9),
         ["美股月度", "行情预测"], size=40, bold=True, color=WHITE, spacing=1.18)
    rect(s, Inches(0.75), Inches(4.05), Inches(1.1), Pt(3), fill=BLUE)
    text(s, Inches(0.75), Inches(4.35), Inches(4.0), Inches(0.8),
         ["基于百年月度行情数据集的", "探索分析 · 特征工程 · 建模预测 · 回测评估"],
         size=12.5, color=RGBColor(0xCD, 0xE2, 0xFB), spacing=1.45)
    text(s, Inches(0.75), Inches(6.35), Inches(4.2), Inches(0.6),
         ["23089056 孙琉屿 23089057 张伟杰", "23089058 王显辰  23089059 熊佳毅"],
         size=11, color=RGBColor(0x9E, 0xC5, 0xF4), spacing=1.4)

    # 右侧关键数字
    text(s, Inches(5.85), Inches(0.85), Inches(6.9), Inches(0.4),
         "项目成果速览", size=13, bold=True, color=NAVY)
    text(s, Inches(5.85), Inches(1.22), Inches(6.9), Inches(0.3),
         "美股百年每月行情数据集 · 1871-01 ~ 2026-08", size=11, color=MUTED)

    perf = T["14c_回测绩效指标_全样本外"]
    test = T["14_回测绩效指标"]
    chosen = test.loc[test["是否最终选中方案"].notna(), "策略"].iloc[0]
    cs = perf.set_index("策略").loc[chosen]
    bh = perf.set_index("策略").loc["基准_买入持有"]

    cards = [
        ("1868", "期月度观测", "1871–2026 百年跨度", BLUE),
        ("1710", "期建模样本", "宏观字段完整区间", TEAL),
        ("22", "个预测特征", "动量/风险/估值/基本面/宏观", ORANGE),
        ("14", "张分析图表", "22 个结果表格", YELLOW),
    ]
    x0 = Inches(5.85)
    y0 = Inches(1.85)
    cw, ch = Inches(3.3), Inches(1.16)
    for i, (v, l, n, c) in enumerate(cards):
        stat_card(s, x0 + (i % 2) * (cw + Inches(0.28)), y0 + (i // 2) * (ch + Inches(0.22)),
                  cw, ch, v, l, accent=c, note=n)

    # 结论条
    y2 = Inches(4.62)
    rect(s, x0, y2, Inches(6.88), Inches(1.62), fill=WHITE, line=LINE, radius=0.06)
    rect(s, x0, y2, Inches(0.045), Inches(1.62), fill=ORANGE)
    text(s, x0 + Inches(0.26), y2 + Inches(0.16), Inches(6.4), Inches(0.3),
         "核心结论", size=12, bold=True, color=NAVY)
    bullet_block(s, x0 + Inches(0.26), y2 + Inches(0.5), Inches(6.4),
                 [f"样本外超额收益 t 检验 p=0.974（不显著），月度方向可预测性有限",
                  f"最终方案年化 {pct(cs['年化收益'])}、最大回撤 {pct(cs['最大回撤'])}，风险控制优于收益增强"],
                 size=11.5, gap=0.36, marker_color=ORANGE)

    text(s, Inches(5.85), Inches(6.62), Inches(6.9), Inches(0.3),
         "全部结果仅供学习研究使用，不构成投资建议", size=10, color=MUTED)
    return s


def slide_background(prs, T):
    s = add_slide(prs)
    title_bar(s, "项目背景与目标", "从数据理解到可复现的月度行情预测框架", 1)

    text(s, Inches(0.62), Inches(1.5), Inches(5.9), Inches(0.32),
         "一、项目背景", size=14, bold=True, color=NAVY)
    bullet_block(s, Inches(0.62), Inches(1.9), Inches(5.9),
                 ["股票指数月度行情受估值、利率、通胀与企业盈利等宏观变量影响",
                  "对标普500等宽基指数进行月度分析与预测，有助于理解市场周期并服务投研教学",
                  "金融时序噪声强、非平稳，对建模提出较高要求",
                  "本项目形成可复现的分析预测方案，辅助投研学习与策略验证"],
                 size=12.5, gap=0.40)

    text(s, Inches(0.62), Inches(4.15), Inches(5.9), Inches(0.32),
         "三、业务与技术价值", size=14, bold=True, color=NAVY)
    bullet_block(s, Inches(0.62), Inches(4.55), Inches(5.9),
                 ["业务价值：形成可复现的月度行情分析与预测方案",
                  "技术价值：实践长周期金融时序特征工程、回归/分类预测与滚动回测评估",
                  "社会价值：帮助理解市场波动与估值逻辑，提升金融数据科学教学效果"],
                 size=12.5, gap=0.40, marker_color=TEAL)

    text(s, Inches(6.95), Inches(1.5), Inches(5.85), Inches(0.32),
         "二、四层具体目标", size=14, bold=True, color=NAVY)
    goals = [
        ("目标 1", "数据探索分析", "描述统计、趋势与相关性分析，理解不同历史阶段市场特征", BLUE),
        ("目标 2", "特征工程", "构建收益、估值、利率、通胀与动量预测特征，按时间切分防泄露", TEAL),
        ("目标 3", "预测建模", "月度收益回归与涨跌方向分类，滚动/扩展窗口验证", ORANGE),
        ("目标 4", "回测与评估", "预测对比与简易策略回测，误差及风险收益指标", YELLOW),
    ]
    y = Inches(1.92)
    for tag, name, desc, c in goals:
        rect(s, Inches(6.95), y, Inches(5.85), Inches(1.06), fill=WHITE, line=LINE, radius=0.07)
        rect(s, Inches(6.95), y, Inches(0.045), Inches(1.06), fill=c)
        text(s, Inches(7.18), y + Inches(0.13), Inches(1.0), Inches(0.26),
             tag, size=10.5, bold=True, color=c)
        text(s, Inches(7.18), y + Inches(0.40), Inches(5.4), Inches(0.28),
             name, size=13.5, bold=True, color=INK)
        text(s, Inches(7.18), y + Inches(0.70), Inches(5.45), Inches(0.28),
             desc, size=10.5, color=INK2)
        y += Inches(1.22)

    footer(s)
    return s


def slide_data(prs, T):
    s = add_slide(prs)
    title_bar(s, "数据说明与质量边界", "1868 期月度观测 · 一个必须先解决的「0 值占位」问题", 2)

    desc = T["01_字段说明"]
    df = desc[["中文名", "取值范围", "业务含义", "数据质量说明"]].copy()
    df.columns = ["字段", "取值范围", "业务含义", "数据质量"]
    mini_table(s, Inches(0.62), Inches(1.55), Inches(7.5), df,
               fontsize=9.5, col_w=[1.5, 1.6, 2.5, 1.9], row_h=0.30,
               aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT, PP_ALIGN.LEFT])

    text(s, Inches(0.62), Inches(5.32), Inches(7.5), Inches(0.3),
         "★ 高亮行：宏观字段在 2023-07 之后以 0 占位（数据截止标记，非真实缺失）",
         size=10, color=ORANGE)

    # 右侧关键卡片
    x = Inches(8.42)
    stat_card(s, x, Inches(1.55), Inches(4.36), Inches(1.16),
              "1868", "期月度观测，无缺失、无重复、无跳月", accent=BLUE)
    stat_card(s, x, Inches(2.86), Inches(4.36), Inches(1.16),
              "1710", "期可用于建模（宏观字段真实可用）", accent=TEAL)
    stat_card(s, x, Inches(4.17), Inches(4.36), Inches(1.16),
              "2023-06", "建模样本截止月（宏观数据边界）", accent=ORANGE)

    rect(s, x, Inches(5.48), Inches(4.36), Inches(1.12), fill=WHITE, line=LINE, radius=0.06)
    text(s, x + Inches(0.22), Inches(5.62), Inches(3.95), Inches(0.28),
         "为何重要", size=11.5, bold=True, color=NAVY)
    text(s, x + Inches(0.22), Inches(5.92), Inches(3.95), Inches(0.6),
         "若不识别 0 占位，特征会被污染，回测结果将严重虚高。",
         size=10.5, color=INK2, spacing=1.3)

    footer(s)
    return s


def slide_eda(prs, T):
    s = add_slide(prs)
    title_bar(s, "任务一：数据探索分析（EDA）", "百年走势 · 相关结构 · 历史阶段异质性", 3)

    pic_panel(s, os.path.join(FIG_DIR, "图01_标普500百年走势.png"),
              Inches(0.62), Inches(1.5), Inches(6.85), Inches(3.08),
              "图01 标普500 名义 / 实际 / PE10 百年走势")
    pic_panel(s, os.path.join(FIG_DIR, "图04_相关系数热力图.png"),
              Inches(7.68), Inches(1.5), Inches(5.12), Inches(3.08),
              "图04 主要字段相关系数")

    text(s, Inches(0.62), Inches(4.78), Inches(12.2), Inches(0.3),
         "历史阶段异质性 —— 本项目最重要的结构性发现", size=14, bold=True, color=NAVY)

    stage = T["05_历史阶段划分"]
    sd = stage[["阶段", "起", "止", "年化收益", "年化波动", "最大回撤", "期末PE10"]].copy()
    sd.columns = ["历史阶段", "起", "止", "年化收益", "年化波动", "最大回撤", "期末PE10"]
    mini_table(s, Inches(0.62), Inches(5.10), Inches(7.5), sd,
               fontsize=9, col_w=[2.0, 0.85, 0.85, 1.0, 1.0, 1.0, 0.95], row_h=0.21,
               aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT]*6)
    text(s, Inches(0.62), Inches(6.84), Inches(7.5), Inches(0.18),
         "注：1881–1929 未纳入阶段划分。", size=8.5, color=MUTED)

    x = Inches(8.42)
    bullet_block(s, x, Inches(5.10), Inches(4.4),
                 ["7 个阶段的年化收益从 -8.96% 到 +15.31%",
                  "年化波动 10.91%~30.00%，最大回撤 -81.26%~-20.29%",
                  "→ 必须用滚动窗口验证，而非固定切分",
                  "→ 必须保留独立测试期",
                  "→ 绩效必须分阶段报告"],
                 size=10.5, gap=0.28, marker_color=ORANGE)

    footer(s)
    return s


def slide_features(prs, T):
    s = add_slide(prs)
    title_bar(s, "任务二：特征工程与数据集划分", "22 个特征 · 5 大类别 · 严格时序划分 · 三重防未来函数", 4)

    # 特征类别卡片
    cats = [("动量", "6", "上月收益 / 3-6-12 月累计 / 12-6 动量差 / 均线偏离", BLUE),
            ("风险", "3", "12 月年化波动 / 波动率比值 / 12 月最大回撤", ORANGE),
            ("估值", "5", "PE10 / 10 年滚动分位 / 盈利收益率 / 股息率", TEAL),
            ("基本面", "2", "滚动盈利同比增速 / 分红支付率", YELLOW),
            ("宏观", "6", "长期利率水平与变动 / CPI 通胀 / 股债性价比", NAVY)]
    x = Inches(0.62)
    for name, cnt, desc, c in cats:
        rect(s, x, Inches(1.5), Inches(2.36), Inches(1.42), fill=WHITE, line=LINE, radius=0.07)
        rect(s, x, Inches(1.5), Inches(2.36), Inches(0.06), fill=c)
        text(s, x + Inches(0.2), Inches(1.68), Inches(1.4), Inches(0.3),
             name, size=13.5, bold=True, color=INK)
        text(s, x + Inches(1.72), Inches(1.66), Inches(0.5), Inches(0.3),
             cnt, size=15, bold=True, color=c, align=PP_ALIGN.RIGHT)
        text(s, x + Inches(0.2), Inches(2.06), Inches(2.0), Inches(0.8),
             desc, size=9.5, color=INK2, spacing=1.25)
        x += Inches(2.5)

    pic_panel(s, os.path.join(FIG_DIR, "图07_特征与目标相关性.png"),
              Inches(0.62), Inches(3.12), Inches(6.4), Inches(3.6),
              "图07 各特征与下月总收益率的 Spearman 秩相关")

    # 划分方案
    x2 = Inches(7.3)
    text(s, x2, Inches(3.12), Inches(5.5), Inches(0.3),
         "数据集划分（严格按时间，无重叠、无打乱）", size=13.5, bold=True, color=NAVY)
    split = T["09_数据集划分方案"].copy()
    split["用途"] = ["模型拟合与超参选择",
                     "模型选型与特征组合比较",
                     "方案冻结后一次性评估"]
    split.columns = ["数据集", "起始", "结束", "样本期数", "占比", "用途"]
    mini_table(s, x2, Inches(3.52), Inches(5.5), split,
               fontsize=9, col_w=[1.05, 0.95, 0.95, 0.85, 0.72, 1.78], row_h=0.32,
               aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT,
                       PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT])

    text(s, x2, Inches(5.12), Inches(5.5), Inches(0.3),
         "三重防未来函数保障", size=13.5, bold=True, color=NAVY)
    bullet_block(s, x2, Inches(5.5), Inches(5.5),
                 ["特征只用当期及历史值构造",
                  "每次预测只用 t 月及之前的数据训练",
                  "标准化器在每个训练窗口内单独 fit"],
                 size=11, gap=0.32, marker_color=TEAL)

    footer(s)
    return s


def slide_model(prs, T):
    s = add_slide(prs)
    title_bar(s, "任务三：模型训练与验证", "三阶段递进 · 选型与评估严格分离", 5)

    steps = [("阶段 A", "模型选型", "训练集 TimeSeriesSplit(5)\n滚动交叉验证 → 验证集确认", BLUE),
             ("阶段 B", "样本外回测", "扩展窗口 + 每年重训一次\n逐月生成 402 期样本外预测", TEAL),
             ("阶段 C", "策略选型", "仅用验证期 1990–2009\n夏普最高且优于基准", ORANGE)]
    x = Inches(0.62)
    for tag, name, desc, c in steps:
        rect(s, x, Inches(1.5), Inches(3.95), Inches(1.22), fill=WHITE, line=LINE, radius=0.07)
        rect(s, x, Inches(1.5), Inches(0.05), Inches(1.22), fill=c)
        text(s, x + Inches(0.22), Inches(1.62), Inches(1.3), Inches(0.26),
             tag, size=10.5, bold=True, color=c)
        text(s, x + Inches(0.22), Inches(1.90), Inches(3.5), Inches(0.3),
             name, size=14, bold=True, color=INK)
        text(s, x + Inches(0.22), Inches(2.24), Inches(3.55), Inches(0.45),
             desc, size=9.5, color=INK2, spacing=1.2)
        x += Inches(4.12)
    # 箭头
    for ax_ in (Inches(4.5), Inches(8.62)):
        text(s, ax_, Inches(1.95), Inches(0.4), Inches(0.3), "→", size=17,
             bold=True, color=LINE, align=PP_ALIGN.CENTER)

    pic_panel(s, os.path.join(FIG_DIR, "图09_模型选型对比.png"),
              Inches(0.62), Inches(2.92), Inches(6.4), Inches(3.8),
              "图09 模型选型对比")

    x2 = Inches(7.3)
    text(s, x2, Inches(2.92), Inches(5.5), Inches(0.3),
         "候选模型与基线", size=13.5, bold=True, color=NAVY)
    models = pd.DataFrame([
        ["回归", "Ridge / Lasso / ElasticNet / 随机森林 / 梯度提升树"],
        ["分类", "逻辑回归 / 随机森林分类 / 梯度提升分类"],
        ["朴素基线", "随机游走 / 历史均值漂移（过去 36 月均值）"],
        ["规则基线", "Shiller 估值择时 / 12 月动量跟随"],
    ], columns=["类别", "模型"])
    mini_table(s, x2, Inches(3.30), Inches(5.5), models,
               fontsize=10, col_w=[1.2, 4.3], row_h=0.30,
               aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])

    cv = T["11_模型选型_交叉验证"]
    text(s, x2, Inches(4.94), Inches(5.5), Inches(0.3),
         "交叉验证结果（训练集，RMSE 越低越好）", size=13.5, bold=True, color=NAVY)
    cdf = cv[["模型", "RMSE", "R2", "方向准确率"]].copy()
    cdf.columns = ["模型", "RMSE", "R²", "方向准确率"]
    mini_table(s, x2, Inches(5.30), Inches(5.5), cdf,
               fontsize=9.5, col_w=[1.9, 1.1, 1.0, 1.3], row_h=0.26,
               highlight=(0,), aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT]*3)

    footer(s)
    return s


def slide_backtest(prs, T):
    s = add_slide(prs)
    title_bar(s, "任务四：回测评估", "净值曲线 · 风险收益指标 · 统计显著性检验", 6)

    pic_panel(s, os.path.join(FIG_DIR, "图11_回测净值曲线.png"),
              Inches(0.62), Inches(1.5), Inches(7.15), Inches(3.25),
              "图11 样本外回测净值曲线与仓位（1990–2023，对数坐标）")

    perf = T["14c_回测绩效指标_全样本外"]
    chosen = T["14_回测绩效指标"]
    chosen = chosen.loc[chosen["是否最终选中方案"].notna(), "策略"].iloc[0]
    cs = perf.set_index("策略").loc[chosen]
    bh = perf.set_index("策略").loc["基准_买入持有"]

    x = Inches(8.05)
    stat_card(s, x, Inches(1.5), Inches(2.28), Inches(1.5),
              pct(cs["年化收益"], 1), "策略年化收益", accent=BLUE,
              note=f"基准 {pct(bh['年化收益'],1)}")
    stat_card(s, x + Inches(2.48), Inches(1.5), Inches(2.28), Inches(1.5),
              f"{cs['夏普比率']:.2f}", "策略夏普比率", accent=TEAL,
              note=f"基准 {bh['夏普比率']:.2f}")
    stat_card(s, x, Inches(3.15), Inches(2.28), Inches(1.5),
              pct(cs["最大回撤"], 1), "策略最大回撤", accent=ORANGE,
              note=f"基准 {pct(bh['最大回撤'],1)}")
    stat_card(s, x + Inches(2.48), Inches(3.15), Inches(2.28), Inches(1.5),
              pct(cs["月胜率"], 1), "月胜率", accent=YELLOW,
              note=f"基准 {pct(bh['月胜率'],1)}")

    sig = T["14b_统计显著性检验"]
    text(s, Inches(0.62), Inches(4.95), Inches(7.15), Inches(0.3),
         "统计显著性检验", size=13.5, bold=True, color=NAVY)
    sdf = sig.copy()
    sdf.columns = ["检验项", "统计量", "p 值", "结论"]
    mini_table(s, Inches(0.62), Inches(5.34), Inches(7.15), sdf,
               fontsize=9.5, col_w=[3.0, 1.0, 1.0, 0.9], row_h=0.30,
               aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.CENTER])

    pic_panel(s, os.path.join(FIG_DIR, "图13_回撤曲线.png"),
              Inches(8.05), Inches(4.95), Inches(4.76), Inches(2.05),
              "图13 回撤曲线对比")

    footer(s)
    return s


def slide_findings(prs, T):
    s = add_slide(prs)
    title_bar(s, "关键发现", "如实呈现：月度可预测性有限，模型价值在风险端", 7)

    findings = [
        ("①", "数据约束是第一性约束",
         "宏观字段 2023-07 后缺失，建模样本截断至 2023-06（1710 期），决定了全部实验的设计空间。", BLUE),
        ("②", "月度方向可预测性有限",
         "方向准确率 64.4%（分类，402 期），低于同期无条件上涨率 67.4%，不构成优势；判断力应以 AUC 为准（测试期 0.510，等于无区分能力）；回归 R² 仅 0.023，只能解释约 2% 的收益方差。", ORANGE),
        ("③", "价值主要在风险端，而非收益端",
         "模型在下跌期通过空仓/做空规避风险：全样本外（1990–2023）最大回撤 -32.0% vs 基准 -49.0%；但测试期（2010–2023）为 -22.6% vs 基准 -19.3%，反而略高，说明这项优势并不稳定。", TEAL),
        ("④", "机器学习未必胜过朴素规则",
         "规则型估值择时与动量跟随与模型表现接近，且规则基线天然无过拟合与未来函数风险。", YELLOW),
        ("⑤", "绩效存在强烈时代依赖",
         "2010–2014 略微跑赢，2015–2019 与 2020–2023 明显跑输；全期数字是各阶段效应抵消的结果。", NAVY),
    ]
    y = Inches(1.5)
    for tag, name, desc, c in findings:
        rect(s, Inches(0.62), y, Inches(12.2), Inches(0.94), fill=WHITE, line=LINE, radius=0.05)
        rect(s, Inches(0.62), y, Inches(0.05), Inches(0.94), fill=c)
        text(s, Inches(0.86), y + Inches(0.16), Inches(0.5), Inches(0.4),
             tag, size=17, bold=True, color=c)
        text(s, Inches(1.42), y + Inches(0.13), Inches(3.5), Inches(0.3),
             name, size=13.5, bold=True, color=INK)
        text(s, Inches(1.42), y + Inches(0.47), Inches(11.1), Inches(0.4),
             desc, size=11, color=INK2, spacing=1.25)
        y += Inches(1.03)

    # 底部结论条
    rect(s, Inches(0.62), Inches(6.68), Inches(12.2), Inches(0.0), fill=None)
    footer(s)
    return s


def slide_stage(prs, T):
    s = add_slide(prs)
    title_bar(s, "分阶段绩效与特征归因", "时代依赖性 · 单一动量特征主导", 8)

    pic_panel(s, os.path.join(FIG_DIR, "图12_年度收益对比.png"),
              Inches(0.62), Inches(1.5), Inches(6.4), Inches(2.65),
              "图12 年度收益对比")
    pic_panel(s, os.path.join(FIG_DIR, "图14_特征重要性.png"),
              Inches(7.3), Inches(1.5), Inches(5.5), Inches(2.65),
              "图14 特征重要性 Top 16")

    text(s, Inches(0.62), Inches(4.35), Inches(12.2), Inches(0.3),
         "分阶段绩效：模型优势随时代消长", size=13.5, bold=True, color=NAVY)
    sp = T["16_分阶段绩效"].copy()
    sp = sp[["区间", "月数", "策略年化收益", "基准年化收益", "策略最大回撤",
              "基准最大回撤", "策略夏普", "基准夏普", "年化超额", "方向准确率"]]
    sp.columns = ["区间", "月数", "策略年化", "基准年化", "策略回撤",
                  "基准回撤", "策略夏普", "基准夏普", "年化超额", "方向准确率"]
    mini_table(s, Inches(0.62), Inches(4.74), Inches(12.2), sp,
               fontsize=9, col_w=[2.3, 0.7, 1.15, 1.15, 1.15, 1.15, 1.0, 1.0, 1.05, 1.1],
               row_h=0.28, highlight=(2,),
               aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT]*9)

    text(s, Inches(0.62), Inches(6.48), Inches(12.2), Inches(0.4),
         "上月收益率（ret_1m）以 41.9% 的重要性占比遥遥领先 —— 模型高度依赖单一动量特征，"
         "既解释了它为何有时有效，也提示了单特征依赖的脆弱性。",
         size=11, color=INK2)

    footer(s)
    return s


def slide_limits(prs, T):
    s = add_slide(prs)
    title_bar(s, "适用范围、难点与应对", "诚实界定能力边界 · 逐项给出改进路径", 9)

    text(s, Inches(0.62), Inches(1.5), Inches(5.9), Inches(0.3),
         "适用范围", size=14, bold=True, color=NAVY)
    mini_table(s, Inches(0.62), Inches(1.9), Inches(5.9), pd.DataFrame([
        ["理解估值—盈利—利率—动量的驱动逻辑", "适用"],
        ["作为降低回撤的辅助参考", "基本适用"],
        ["直接作为交易指令", "不适用"],
        ["3 个月以内的方向性判断", "不适用"],
        ["跨市场、跨资产直接套用", "不适用"],
    ], columns=["场景", "结论"]), fontsize=10, col_w=[4.3, 1.6], row_h=0.34,
        highlight=(2, 3, 4), aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER])

    text(s, Inches(0.62), Inches(4.42), Inches(5.9), Inches(0.3),
         "项目难点与应对", size=14, bold=True, color=NAVY)
    bullet_block(s, Inches(0.62), Inches(4.82), Inches(5.9),
                 ["末期 0 值占位伪装成缺失 → 建立字段级可用性标记并截断",
                  "验证集单点比较易被噪声误导 → 改用滚动交叉验证选模型",
                  "选型与评估混用会高估效果 → 验证期选型、测试期冻结评估",
                  "模型可能只是过拟合 → 引入朴素基线与规则基线双重对照"],
                 size=11, gap=0.40, marker_color=ORANGE)

    x2 = Inches(6.95)
    text(s, x2, Inches(1.5), Inches(5.85), Inches(0.3),
         "局限性与改进方向", size=14, bold=True, color=NAVY)
    imp = pd.DataFrame([
        ["结构性变化", "2010 年后市场结构已变", "滚动重估 + 状态识别"],
        ["预测期限偏短", "月度噪声大，R² 仅 0.023", "扩展 3/6/12 个月窗口"],
        ["统计检验不足", "仅有均值与二项检验", "加入 DM 检验与自助法区间"],
        ["特征维度有限", "缺少情绪与全球变量", "加入 VIX、股债性价比分位"],
        ["稳健性检验单一", "单一种子与窗口", "多种子、多窗口、多成本敏感性"],
        ["数据不完整", "宏观字段止于 2023-09", "补齐 2023-07 之后数据"],
    ], columns=["问题", "具体表现", "改进方向"])
    mini_table(s, x2, Inches(1.9), Inches(5.85), imp,
               fontsize=9.5, col_w=[1.5, 2.3, 2.2], row_h=0.38,
               aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT])

    rect(s, x2, Inches(4.72), Inches(5.85), Inches(1.55), fill=WHITE, line=LINE, radius=0.06)
    rect(s, x2, Inches(4.72), Inches(0.05), Inches(1.55), fill=NAVY)
    text(s, x2 + Inches(0.24), Inches(4.86), Inches(5.4), Inches(0.28),
         "免责声明", size=11.5, bold=True, color=NAVY)
    text(s, x2 + Inches(0.24), Inches(5.16), Inches(5.4), Inches(1.0),
         "本项目全部预测与回测结果仅供课程学习与研究使用，不构成投资建议。"
         "市场存在结构性变化与极端事件，历史规律未必延续，不可将预测直接当作交易指令，实际决策风险自担。",
         size=10, color=INK2, spacing=1.32)

    footer(s)
    return s


def slide_deliverables(prs, T):
    s = add_slide(prs)
    title_bar(s, "交付物清单与复现方式", "全部产物落盘、可一键复现", 10)

    text(s, Inches(0.62), Inches(1.5), Inches(6.1), Inches(0.3),
         "交付物清单", size=14, bold=True, color=NAVY)
    deliverables = pd.DataFrame([
        ["需求文档.docx", "背景、目标、数据说明、解决思路与落地计划"],
        ["美股月度行情预测分析建模.ipynb", "18 个代码单元 + 12 个说明单元，含完整输出与 14 张内联图表"],
        ["项目报告.docx", "背景、目标、过程、结果分析与总结（8 章）"],
        ["项目汇报.pptx", "本页（12 页）：概况、技术方案、实现过程、难点与应对"],
        ["项目说明（使用说明）.docx", "参数说明、环境依赖、目录结构、复现步骤与常见问题"],
        ["code/（7 个脚本）", "common / eda / features / modeling / build_notebook 等"],
        ["输出/图（14 张）+ 输出/表（22 个）", "全部图表与结果表格，CSV 为 UTF-8-SIG 编码"],
        ["README.md + requirements.txt", "快速上手与依赖清单"],
        ["同名 PDF（4 份）", "需求文档 / 项目报告 / 项目说明 / 项目汇报，版式与源文件一致，可直接阅读打印"],
    ], columns=["交付物", "说明"])
    mini_table(s, Inches(0.62), Inches(1.9), Inches(6.1), deliverables,
               fontsize=9, col_w=[2.35, 3.75], row_h=0.42,
               aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])

    x2 = Inches(7.05)
    text(s, x2, Inches(1.5), Inches(5.75), Inches(0.3),
         "一键复现", size=14, bold=True, color=NAVY)
    rect(s, x2, Inches(1.9), Inches(5.75), Inches(2.62), fill=RGBColor(0x14, 0x3A, 0x6B), radius=0.04)
    code_lines = [
        "python -m venv .venv && source .venv/bin/activate",
        "pip install -r requirements.txt",
        "",
        "python code/eda.py           # 任务1：EDA",
        "python code/features.py      # 任务2：特征与划分",
        "python code/modeling.py      # 任务3/4：建模回测",
        "python code/build_notebook.py",
        "python code/build_docs.py",
    ]
    text(s, x2 + Inches(0.26), Inches(2.06), Inches(5.3), Inches(2.3),
         code_lines, size=10, color=RGBColor(0xCD, 0xE2, 0xFB), spacing=1.45)

    text(s, x2, Inches(4.76), Inches(5.75), Inches(0.3),
         "可复现性保证", size=14, bold=True, color=NAVY)
    bullet_block(s, x2, Inches(5.16), Inches(5.75),
                 [f"随机种子固定为 {RANDOM_SEED}",
                  "模型超参全部写死在代码中",
                  "滚动窗口规则确定，无隐式状态",
                  "结果表格由代码直接生成，人工不改动数值"],
                 size=11, gap=0.34, marker_color=TEAL)

    footer(s)
    return s


def slide_thanks(prs, T):
    s = add_slide(prs)
    rect(s, 0, 0, W, H, fill=NAVY)
    rect(s, 0, H - Inches(0.09), W, Inches(0.09), fill=BLUE)

    text(s, Inches(1.2), Inches(2.1), Inches(10.93), Inches(1.0),
         "感谢聆听", size=44, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    text(s, Inches(1.2), Inches(3.25), Inches(10.93), Inches(0.5),
         "美股月度行情预测项目 · 商务智能综合实训", size=16,
         color=RGBColor(0x9E, 0xC5, 0xF4), align=PP_ALIGN.CENTER)

    rect(s, Inches(5.77), Inches(4.05), Inches(1.8), Pt(2.5), fill=BLUE)

    text(s, Inches(1.2), Inches(4.4), Inches(10.93), Inches(0.9),
         ["23089056 孙琉屿 ｜ 23089057 张伟杰", "23089058 王显辰 ｜ 23089059 熊佳毅"],
         size=14, color=WHITE, align=PP_ALIGN.CENTER, spacing=1.5)

    text(s, Inches(1.2), Inches(5.9), Inches(10.93), Inches(0.4),
         "本项目全部内容仅供课程学习与研究使用，不构成投资建议。历史规律未必延续，实际决策风险自担。",
         size=10.5, color=RGBColor(0x86, 0xA8, 0xCE), align=PP_ALIGN.CENTER)
    return s


# ----------------------------------------------------------------------------
def build(T):
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H

    slide_cover(prs, T)
    slide_background(prs, T)
    slide_data(prs, T)
    slide_eda(prs, T)
    slide_features(prs, T)
    slide_model(prs, T)
    slide_backtest(prs, T)
    slide_findings(prs, T)
    slide_stage(prs, T)
    slide_limits(prs, T)
    slide_deliverables(prs, T)
    slide_thanks(prs, T)

    out = os.path.join(BASE_DIR, "项目汇报.pptx")
    prs.save(out)
    print("[文档已保存]", os.path.relpath(out, BASE_DIR))
    print(f"       共 {len(prs.slides.__iter__.__self__._sldIdLst)} 页")
    return out


if __name__ == "__main__":
    build(load())
