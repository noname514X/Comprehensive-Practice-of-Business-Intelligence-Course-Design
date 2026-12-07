# -*- coding: utf-8 -*-
"""生成项目汇报 PPTX（16:9），美观且中文字体正确。"""
import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "输出" / "图"
OUT = ROOT / "输出" / "项目汇报.pptx"

# ---------- 配色 ----------
NAVY   = RGBColor(0x0F, 0x2C, 0x4C)   # 主色 深藏青
TEAL   = RGBColor(0x0E, 0x7C, 0x86)   # 辅色 青
GOLD   = RGBColor(0xC9, 0x9A, 0x3E)   # 点缀 金
CRIM   = RGBColor(0xB0, 0x3A, 0x2E)   # 警示 红
INK    = RGBColor(0x22, 0x2A, 0x35)   # 正文
GREY   = RGBColor(0x6B, 0x76, 0x85)   # 次要文字
LIGHT  = RGBColor(0xF2, 0xF5, 0xF8)   # 浅底
LINE   = RGBColor(0xD8, 0xDF, 0xE7)
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)

CN = "Songti SC"          # 正文中文字体
CN_H = "Heiti SC"        # 标题中文字体
EN = "Arial"

W, H = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]

M = json.loads((ROOT / "输出" / "表" / "聚类评估指标.json").read_text(encoding="utf-8"))


# ---------- 基础工具 ----------
def rect(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, lw=1.0):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line; s.line.width = Pt(lw)
    s.shadow.inherit = False
    return s


def tb(slide, x, y, w, h, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    t = slide.shapes.add_textbox(x, y, w, h)
    tf = t.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    tf.paragraphs[0].alignment = align
    return tf


def put(tf, text, size=18, color=INK, bold=False, font=CN, align=None,
        space_after=6, space_before=0, first=False, line=1.25):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align if align is not None else tf.paragraphs[0].alignment
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    p.line_spacing = line
    r = p.add_run(); r.text = text
    f = r.font
    f.size = Pt(size); f.bold = bold; f.color.rgb = color; f.name = font
    # 东亚字体
    from pptx.oxml.ns import qn
    rPr = r._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        e = rPr.find(qn(tag))
        if e is None:
            e = rPr.makeelement(qn(tag), {}); rPr.append(e)
        e.set("typeface", font)
    return p


def title_bar(slide, no, title, sub=None):
    """统一页眉：左侧竖条 + 标题 + 右上角页码带"""
    rect(slide, 0, 0, W, Inches(0.06), fill=NAVY)
    rect(slide, Inches(0.55), Inches(0.42), Inches(0.075), Inches(0.52), fill=TEAL)
    tf = tb(slide, Inches(0.78), Inches(0.36), Inches(9.6), Inches(0.7))
    put(tf, title, size=27, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
    if sub:
        tf2 = tb(slide, Inches(0.78), Inches(1.02), Inches(11.4), Inches(0.34))
        put(tf2, sub, size=13.5, color=GREY, first=True, space_after=0)
    # 页脚
    rect(slide, Inches(0.55), Inches(7.02), Inches(12.23), Emu(9525), fill=LINE)
    tf3 = tb(slide, Inches(0.55), Inches(7.10), Inches(8.0), Inches(0.3))
    put(tf3, "医疗保险金欺诈发现  ·  商务智能综合实训", size=10.5, color=GREY, first=True, space_after=0)
    tf4 = tb(slide, Inches(11.6), Inches(7.10), Inches(1.18), Inches(0.3), align=PP_ALIGN.RIGHT)
    put(tf4, f"{no:02d}", size=11, color=TEAL, bold=True, first=True, space_after=0, align=PP_ALIGN.RIGHT)


def add_pic(slide, name, x, y, w=None, h=None):
    """按给定宽/高等比缩放放入；若同时给 max_w/max_h 则内接于该框内并水平居中。"""
    from PIL import Image
    p = FIG / name
    iw, ih = Image.open(p).size
    if w is not None and h is not None:
        sc = min(w / iw, h / ih)
        nw, nh = int(iw * sc), int(ih * sc)
        x = x + int((w - nw) / 2)
        return slide.shapes.add_picture(str(p), x, y, width=nw, height=nh)
    if w:
        return slide.shapes.add_picture(str(p), x, y, width=w)
    return slide.shapes.add_picture(str(p), x, y, height=h)


def card(slide, x, y, w, h, title, value, note=None, accent=TEAL):
    rect(slide, x, y, w, h, fill=LIGHT)
    rect(slide, x, y, Inches(0.05), h, fill=accent)
    tf = tb(slide, x + Inches(0.24), y + Inches(0.16), w - Inches(0.42), h - Inches(0.3))
    put(tf, title, size=12.5, color=GREY, first=True, space_after=3)
    put(tf, value, size=25, color=accent, bold=True, font=CN_H, space_after=2)
    if note:
        put(tf, note, size=11, color=INK, space_after=0)


def bullet(tf, text, size=15, color=INK, bold=False, first=False, indent=0.0, space_after=9):
    p = put(tf, "▍ " + text, size=size, color=color, bold=bold, first=first,
            space_after=space_after, line=1.35)
    p.level = 0
    return p


def table(slide, x, y, w, rows, col_w, header_fill=NAVY, fsize=11.5, row_h=Inches(0.34)):
    """rows: list of list[str]；首行为表头"""
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, x, y, w, row_h * nr)
    tblx = shp.table
    tblx.first_row = True
    for j, cw in enumerate(col_w):
        tblx.columns[j].width = Emu(int(w * cw))
    for i, row in enumerate(rows):
        tblx.rows[i].height = row_h
        for j, val in enumerate(row):
            cell = tblx.cell(i, j)
            cell.margin_left = Inches(0.08); cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if (i == 0 or j > 0) else PP_ALIGN.LEFT
            r = p.add_run(); r.text = str(val)
            f = r.font
            f.size = Pt(fsize); f.name = CN
            f.bold = (i == 0)
            f.color.rgb = WHITE if i == 0 else INK
            from pptx.oxml.ns import qn
            rPr = r._r.get_or_add_rPr()
            for tag in ("a:ea", "a:cs"):
                e = rPr.find(qn(tag))
                if e is None:
                    e = rPr.makeelement(qn(tag), {}); rPr.append(e)
                e.set("typeface", CN)
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if i == 0 else (WHITE if i % 2 else LIGHT)
    return shp


# =========================================================
# 1. 封面
# =========================================================
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, H, fill=NAVY)
rect(s, 0, Inches(6.55), W, Inches(0.95), fill=TEAL)
# 装饰圆
for i, (cx, r, col) in enumerate([(11.6, 2.5, RGBColor(0x16,0x3A,0x60)),
                                  (12.6, 1.5, RGBColor(0x14,0x46,0x5E))]):
    rect(s, Inches(cx - r), Inches(1.0 - r), Inches(r*2), Inches(r*2), fill=col, shape=MSO_SHAPE.OVAL)

tf = tb(s, Inches(1.0), Inches(1.55), Inches(10.5), Inches(0.5))
put(tf, "商务智能综合实训  ·  项目实战", size=15, color=GOLD, bold=True, first=True, space_after=0)

tf = tb(s, Inches(1.0), Inches(2.15), Inches(10.8), Inches(1.9))
put(tf, "医疗保险金欺诈发现", size=54, color=WHITE, bold=True, font=CN_H, first=True, space_after=10, line=1.15)
put(tf, "基于无监督聚类的欺诈线索挖掘与类群迁移分析", size=22, color=RGBColor(0xC9,0xD6,0xE4), space_after=0)

rect(s, Inches(1.0), Inches(4.32), Inches(1.5), Inches(0.045), fill=GOLD)

tf = tb(s, Inches(1.0), Inches(4.68), Inches(6.2), Inches(1.3))
put(tf, "小组成员", size=13, color=RGBColor(0x9F,0xB4,0xC9), bold=True, first=True, space_after=7)
for i, member in enumerate(M["小组"]):
    put(tf, member, size=15.5, color=WHITE, space_after=4)

tf = tb(s, Inches(8.0), Inches(4.68), Inches(4.4), Inches(1.3))
put(tf, "数据规模", size=13, color=RGBColor(0x9F,0xB4,0xC9), bold=True, first=True, space_after=7)
d = M["数据"]
put(tf, f"{d['投保人总数']} 名投保人  ·  {d['机构总数']} 家医疗机构", size=15.5, color=WHITE, space_after=4)
put(tf, f"{d['索赔记录数']:,} 条索赔记录  ·  {d['时间范围']}", size=15.5, color=WHITE, space_after=0)

tf = tb(s, Inches(1.0), Inches(6.75), Inches(11.3), Inches(0.5))
put(tf, "任务书版本 V1.0.0    |    数据年份 2001    |    复现随机种子 42", size=13, color=WHITE, first=True, space_after=0)


# =========================================================
# 2. 目录
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 2, "汇报目录", "CONTENTS")
items = [
    ("01", "项目背景与任务理解", "保险欺诈的现实挑战、任务书要求与总体技术路线"),
    ("02", "数据概览与质量清洗", "三张业务表结构、七项清洗规则及其执行结果"),
    ("03", "探索性数据分析", "金额右偏、主体活跃度、时序与类别差异"),
    ("04", "特征工程与建模总体", "六维特征体系、活跃主体口径与标准化流程"),
    ("05", "投保人无监督聚类", "选 K 依据、簇画像解读与风险识别"),
    ("06", "医疗机构无监督聚类", "K-Means 分群结果与机构画像"),
    ("07", "类群迁移与风险名单", "上下半年迁移矩阵、风险分排序与疑似名单"),
    ("08", "模型评价与业务结论", "聚类指标、评估体系、结论与建议"),
]
for i, (no, t, d_) in enumerate(items):
    col, row = i // 4, i % 4
    x = Inches(0.75) + col * Inches(6.15)
    y = Inches(1.55) + row * Inches(1.32)
    rect(s, x, y, Inches(0.62), Inches(0.62), fill=TEAL if col == 0 else NAVY)
    tfn = tb(s, x, y + Inches(0.10), Inches(0.62), Inches(0.45), align=PP_ALIGN.CENTER)
    put(tfn, no, size=19, color=WHITE, bold=True, font=CN_H, first=True, space_after=0, align=PP_ALIGN.CENTER)
    tf = tb(s, x + Inches(0.82), y - Inches(0.02), Inches(5.1), Inches(1.0))
    put(tf, t, size=17, color=NAVY, bold=True, font=CN_H, first=True, space_after=4)
    put(tf, d_, size=12.5, color=GREY, space_after=0)


# =========================================================
# 3. 项目背景
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 3, "项目背景与任务理解", "为什么用无监督聚类做欺诈线索发现")
tf = tb(s, Inches(0.75), Inches(1.5), Inches(6.0), Inches(0.4))
put(tf, "现实痛点", size=17, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rows = [
    ["维度", "典型欺诈形态", "本项目使用的行为信号"],
    ["频次异常", "短期高频次、拆分式就医", "索赔次数、活跃天数、涉及机构数"],
    ["金额异常", "大额、重复、虚高计费", "账单总额、均值、最大单笔占比"],
    ["结构异常", "单一机构/单一诊断高度集中", "涉及机构数、涉及诊断数、变异系数"],
    ["时间异常", "阶段内突击、半年间突变", "H1/H2 频次与金额、类群迁移"],
    ["对象异常", "医院端服务量远超同类", "服务投保人数、人均账单额"],
]
table(s, Inches(0.75), Inches(1.95), Inches(7.05), rows, [0.15, 0.42, 0.43], fsize=11.5)

tf = tb(s, Inches(8.15), Inches(1.5), Inches(4.5), Inches(0.4))
put(tf, "任务书要点 → 我们的对应做法", size=17, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rows2 = [
    ["任务书要求", "落地方式"],
    ["多表数据清洗与整合", "三表关联 + 7 条清洗规则，留痕可复现"],
    ["构造业务特征并聚类", "六维特征体系，投保人/机构分别建模"],
    ["合理选择聚类数 K", "轮廓+CH+DB 综合评分，附规模约束"],
    ["识别疑似欺诈主体", "风险簇 + 个体风险分 + 迁移类型分层"],
    ["评价与结论建议", "指标固化、局限性说明、核查建议"],
]
table(s, Inches(8.15), Inches(1.95), Inches(4.45), rows2, [0.42, 0.58], fsize=11)

rect(s, Inches(0.75), Inches(5.35), Inches(11.85), Inches(1.42), fill=LIGHT)
rect(s, Inches(0.75), Inches(5.35), Inches(0.05), Inches(1.42), fill=GOLD)
tf = tb(s, Inches(1.0), Inches(5.5), Inches(11.4), Inches(1.15))
put(tf, "核心思路", size=13.5, color=GOLD, bold=True, font=CN_H, first=True, space_after=5)
put(tf, "欺诈标签本身不存在，因此不能做监督分类。我们转而刻画「主体行为长什么样」，"
        "用 K-Means 在标准化特征空间里把投保人和医疗机构分成若干行为同质群体，"
        "再结合业务量与时间维度识别离群群体 —— 聚类不判定欺诈，只把值得人工核查的主体排在最前面。",
    size=14, color=INK, space_after=0, line=1.4)


# =========================================================
# 4. 技术路线
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 4, "总体技术路线", "从原始三表到可核查名单的七步闭环")
steps = [
    ("01", "数据接入", "GBK 解码\n三表装载", TEAL),
    ("02", "清洗治理", "去重/主键\n日期/孤儿", TEAL),
    ("03", "EDA 探查", "分布·活跃度\n时序·类别", TEAL),
    ("04", "特征工程", "六维特征\nlog1p+标准化", GOLD),
    ("05", "无监督聚类", "投保人 K=4\n机构 K=3", CRIM),
    ("06", "迁移分析", "全局模型预测\nH1×H2 矩阵", CRIM),
    ("07", "风险名单", "风险分排序\n优先级分层", NAVY),
]
bw, gap = Inches(1.52), Inches(0.20)
x0 = Inches(0.78)
for i, (no, t, d_, col) in enumerate(steps):
    x = x0 + i * (bw + gap)
    rect(s, x, Inches(2.05), bw, Inches(2.35), fill=LIGHT)
    rect(s, x, Inches(2.05), bw, Inches(0.09), fill=col)
    tfn = tb(s, x, Inches(2.32), bw, Inches(0.45), align=PP_ALIGN.CENTER)
    put(tfn, no, size=26, color=col, bold=True, font=CN_H, first=True, space_after=0, align=PP_ALIGN.CENTER)
    tf = tb(s, x + Inches(0.08), Inches(2.95), bw - Inches(0.16), Inches(1.3), align=PP_ALIGN.CENTER)
    put(tf, t, size=14.5, color=NAVY, bold=True, font=CN_H, first=True, space_after=6, align=PP_ALIGN.CENTER)
    for ln in d_.split("\n"):
        put(tf, ln, size=11.5, color=GREY, space_after=2, align=PP_ALIGN.CENTER)
    if i < len(steps) - 1:
        ar = rect(s, x + bw + Inches(0.03), Inches(3.05), Inches(0.14), Inches(0.34),
                  fill=RGBColor(0xB9,0xC4,0xD0), shape=MSO_SHAPE.RIGHT_ARROW)

tf = tb(s, Inches(0.78), Inches(4.72), Inches(11.85), Inches(0.4))
put(tf, "关键技术决策", size=16, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
dec = [
    ("只对活跃主体聚类", "96 名投保人 / 89 家机构全年零索赔，纳入会污染距离度量；保留在特征表但不进聚类"),
    ("静态属性不进距离计算", "性别、保障计划等仅用于事后业务解释，避免 One-Hot 主导欧氏距离"),
    ("H1/H2 用同一全局模型", "分半独立训练会因簇序漂移无法对齐，改为用全样本模型直接预测两个半年"),
]
for i, (t, d_) in enumerate(dec):
    x = Inches(0.78) + i * Inches(3.98)
    rect(s, x, Inches(5.18), Inches(3.72), Inches(1.62), fill=WHITE, line=LINE)
    rect(s, x, Inches(5.18), Inches(0.05), Inches(1.62), fill=TEAL)
    tf = tb(s, x + Inches(0.22), Inches(5.34), Inches(3.36), Inches(1.35))
    put(tf, "◆ " + t, size=13.5, color=NAVY, bold=True, font=CN_H, first=True, space_after=5)
    put(tf, d_, size=11.5, color=GREY, space_after=0, line=1.35)


# =========================================================
# 5. 数据概览
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 5, "数据概览：三张业务表", "Policy_Holder / Provider / Claim")
rows = [
    ["文件", "粒度", "行数", "编码", "关键字段"],
    ["Policy_Holder", "投保人", "400", "GBK", "投保人编号、Age、Sex、ProgramCode、MEDcode"],
    ["Provider", "医疗机构", "500", "GBK", "机构编号、机构大类、专科大类、Location"],
    ["Claim", "索赔事件", "9,462", "GBK", "索赔编号、投保人编号、机构编号、账单金额、住院起止时间"],
]
table(s, Inches(0.75), Inches(1.5), Inches(11.85), rows, [0.16, 0.10, 0.08, 0.08, 0.58], fsize=12, row_h=Inches(0.42))
card(s, Inches(0.75), Inches(3.35), Inches(2.85), Inches(1.32), "投保人总数", f"{d['投保人总数']}", f"有索赔 {d['有索赔投保人数']} 人（76%）", TEAL)
card(s, Inches(3.78), Inches(3.35), Inches(2.85), Inches(1.32), "医疗机构总数", f"{d['机构总数']}", f"有索赔 {d['有索赔机构数']} 家（82%）", TEAL)
card(s, Inches(6.81), Inches(3.35), Inches(2.85), Inches(1.32), "索赔记录数", f"{d['索赔记录数']:,}", "清洗后（原始 9,462）", GOLD)
card(s, Inches(9.84), Inches(3.35), Inches(2.76), Inches(1.32), "账单金额合计", f"{d['账单金额合计']/1e8:.2f} 亿", f"中位数 {d['账单金额中位数']:,} 元", NAVY)

tf = tb(s, Inches(0.75), Inches(5.0), Inches(11.85), Inches(0.4))
put(tf, "数据质量画像", size=16, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rows2 = [
    ["观察项", "结论", "对建模的含义"],
    ["账单金额分布", f"中位数 {d['账单金额中位数']:,} 元 vs 均值 {d['账单金额均值']:,} 元，显著右偏", "必须 log1p + 标准化，否则极端值主导欧氏距离"],
    ["主体活跃度", "24% 投保人、18% 机构全年零索赔", "沉默主体不进聚类，但保留在特征表并单列标记"],
    ["时间覆盖", f"{d['时间范围']}，全年连续；H1 {d['H1索赔数']:,} 条 / H2 {d['H2索赔数']:,} 条", "半年切分用于类群迁移分析"],
    ["重复记录", f"Claim 完全重复 {d['清洗剔除重复行']} 行", "按索赔编号去重，剔除日志留痕"],
]
table(s, Inches(0.75), Inches(5.42), Inches(11.85), rows2, [0.16, 0.36, 0.48], fsize=11.5)


# =========================================================
# 6. 数据清洗
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 6, "数据质量与清洗治理", "7 条规则、每一步都有日志与依据")
rows = [
    ["编号", "规则", "依据", "执行结果"],
    ["C1", "完全重复行剔除", "同一索赔编号下的完全相同记录", f"剔除 {d['清洗剔除重复行']} 行，剩 {d['索赔记录数']:,} 行"],
    ["C2", "主键标准化为字符串", "编号为整型，统一后避免精度与前导零问题", "3 张表主键全部转 str"],
    ["C3", "日期解析与校验", "住院起止时间需可解析且落在年度内", "解析失败 0 条，范围 2001-01-01 ~ 2001-12-31"],
    ["C4", "住院时长一致性", "时长与起止日期差值应一致（容差 2 天）", "不一致 0 条，异常计入标志位"],
    ["C5", "支付/账单金额校验", "支付总额不应超过账单总额", "异常 5 条，已标记；报销率中位数 0.9715"],
    ["C6", "孤儿记录清理", "索赔的投保人/机构必须存在于主表", "孤儿投保人 0、孤儿机构 0"],
    ["C7", "半年标签派生", "按住院开始时间月份划分 H1 / H2", f"H1 {d['H1索赔数']:,} 条，H2 {d['H2索赔数']:,} 条"],
]
table(s, Inches(0.75), Inches(1.52), Inches(11.85), rows, [0.07, 0.22, 0.36, 0.35], fsize=11.5, row_h=Inches(0.4))
rect(s, Inches(0.75), Inches(4.85), Inches(11.85), Inches(1.0), fill=LIGHT)
rect(s, Inches(0.75), Inches(4.85), Inches(0.05), Inches(1.0), fill=TEAL)
tf = tb(s, Inches(1.02), Inches(5.0), Inches(11.4), Inches(0.75))
put(tf, "清洗原则：可追溯、不臆测、不静默", size=13.5, color=TEAL, bold=True, font=CN_H, first=True, space_after=5)
put(tf, "每条规则记录命中行数并写入 清洗日志.csv；仅剔除「确定错误」（重复行、孤儿记录），"
        "对「可疑但无法判定」的记录只打标志位、保留原值，确保信息不丢失。",
    size=13, color=INK, space_after=0, line=1.35)


# =========================================================
# 7. EDA
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 7, "探索性数据分析", "四个问题：规模、金额、时间、结构")
add_pic(s, "01_索赔金额分布.png", Inches(0.7), Inches(1.5), w=Inches(6.05), h=Inches(2.5))
add_pic(s, "04_时间与金额趋势.png", Inches(6.9), Inches(1.5), w=Inches(5.85), h=Inches(2.5))
tf = tb(s, Inches(0.75), Inches(4.15), Inches(5.9), Inches(0.4))
put(tf, "图1  索赔金额分布特征", size=13, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
tf = tb(s, Inches(6.95), Inches(4.15), Inches(5.8), Inches(0.4))
put(tf, "图4  时间维度：月度趋势与上下半年对比", size=13, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rect(s, Inches(0.75), Inches(4.62), Inches(11.85), Inches(2.15), fill=LIGHT)
tf = tb(s, Inches(1.02), Inches(4.78), Inches(11.4), Inches(1.9))
put(tf, "核心发现", size=13.5, color=GOLD, bold=True, font=CN_H, first=True, space_after=6)
for t in ["金额显著右偏：中位数 31,893 元远低于均值 39,068 元，少数主体金额极大 → 聚类前必须做 log1p 变换",
          "索赔在机构间高度不均衡：单机构索赔数中位数 10、均值 23、最大 336 → 频次 + 规模是分群主轴",
          "各主体单笔均价差异很小（簇间 z 值 ±0.15 以内）→ 真正区分主体的是索赔频次与累计规模，这直接决定了特征取舍"]:
    bullet(tf, t, size=13, first=(t.startswith("金额显著")), space_after=6)


# =========================================================
# 8. 特征工程
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 8, "特征工程与建模总体", "六维行为特征 + 统一标准化")
dims = [
    ("频次", "索赔次数", TEAL),
    ("规模", "账单总额 / 均值 / 最大", TEAL),
    ("结构", "金额变异系数 / 最大单笔占比 / 涉及机构数 / 涉及诊断数", GOLD),
    ("密度", "服务投保人数 / 人均账单额", GOLD),
    ("时间", "住院总时长 / H1-H2 频次与金额", TEAL),
    ("分布", "报销率 / 金额分位 / 活跃天数", GREY),
]
tf = tb(s, Inches(0.75), Inches(1.45), Inches(6.3), Inches(0.4))
put(tf, "特征体系（六个维度）", size=16, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
for i, (t, d_, col) in enumerate(dims):
    y = Inches(1.95) + i * Inches(0.79)
    rect(s, Inches(0.75), y, Inches(6.3), Inches(0.68), fill=LIGHT)
    rect(s, Inches(0.75), y, Inches(0.05), Inches(0.68), fill=col)
    tf = tb(s, Inches(0.98), y + Inches(0.06), Inches(6.0), Inches(0.58))
    put(tf, t, size=13.5, color=col, bold=True, font=CN_H, first=True, space_after=1)
    put(tf, d_, size=11.5, color=INK, space_after=0)

tf = tb(s, Inches(7.35), Inches(1.45), Inches(5.3), Inches(0.4))
put(tf, "建模总体与预处理", size=16, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rows = [
    ["环节", "做法"],
    ["总体口径", "活跃主体：投保人 304/400，机构 411/500"],
    ["聚类维度", "投保人 8 维，机构 8 维"],
    ["偏态处理", "账单总额/均值/住院时长 → log1p"],
    ["标准化", "StandardScaler，H1/H2 共用同一 scaler"],
    ["静态属性", "不进距离计算，仅用于事后画像解读"],
    ["可复现性", "random_state=42，n_init=30"],
]
table(s, Inches(7.35), Inches(1.95), Inches(5.25), rows, [0.28, 0.72], fsize=11.5, row_h=Inches(0.38))
rect(s, Inches(0.75), Inches(6.72), Inches(11.85), Inches(0.0), fill=WHITE)
tf = tb(s, Inches(0.75), Inches(6.55), Inches(11.85), Inches(0.4))
put(tf, "为什么剔除静态属性？  早期版本将性别、保障计划、机构大类做 One-Hot 参与距离计算，"
        "投保人轮廓系数仅 0.32；剔除后提升至 0.4609 —— 静态属性区分的是「人是谁」，不是「行为像不像」，后者才是欺诈线索。",
    size=12, color=GREY, first=True, space_after=0, line=1.35)


# =========================================================
# 9. 选K方法
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 9, "聚类数 K 的选择方法", "三指标综合评分 + 最小簇规模约束")
tf = tb(s, Inches(0.75), Inches(1.45), Inches(11.85), Inches(0.5))
put(tf, "综合评分 = 0.40 × 归一化轮廓系数  +  0.30 × 归一化 CH 指数  +  0.30 × (1 − 归一化 DB 指数)",
    size=15, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rows = [
    ["K", "轮廓系数", "CH 指数", "DB 指数", "簇内平方和", "最小簇规模", "簇规模", "综合评分"],
    ["2", "0.4178", "255.41", "0.8551", "1317.64", "93", "211 / 93", "0.5246"],
    ["3", "0.4561", "301.21", "0.8609", "810.30", "51", "51 / 177 / 76", "0.8693"],
    ["4", "0.4609", "280.45", "0.7286", "639.25", "25", "175 / 73 / 25 / 31", "0.8896  ← 最优"],
    ["5", "0.3510", "289.40", "0.9253", "499.22", "24", "102/63/24/27/88", "0.4582"],
    ["6", "0.3167", "273.51", "1.0575", "435.14", "24", "27/44/24/91/48/70", "0.1610"],
]
table(s, Inches(0.75), Inches(2.05), Inches(7.35), rows, [0.06,0.12,0.12,0.11,0.13,0.13,0.20,0.13],
      fsize=11.5, row_h=Inches(0.36))
add_pic(s, "07_投保人选K曲线.png", Inches(8.35), Inches(2.0), w=Inches(4.3), h=Inches(1.75))
tf = tb(s, Inches(8.35), Inches(3.85), Inches(4.3), Inches(0.4))
put(tf, "图7  投保人聚类选 K 曲线", size=12.5, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rect(s, Inches(0.75), Inches(4.5), Inches(7.35), Inches(2.3), fill=LIGHT)
rect(s, Inches(0.75), Inches(4.5), Inches(0.05), Inches(2.3), fill=TEAL)
tf = tb(s, Inches(1.02), Inches(4.66), Inches(6.9), Inches(2.05))
put(tf, "选择依据", size=13.5, color=TEAL, bold=True, font=CN_H, first=True, space_after=6)
for t in ["轮廓系数在 K=4 达峰 0.4609，且 DB 指数最低 0.7286 —— 内部紧致度与分离度同时最优",
          "最小簇规模约束 max(3, 1%·n)：K=4 时最小簇 25 人，业务上仍可解读，不产生「噪声簇」",
          "K≥5 后轮廓系数骤降、DB 上升，综合评分断崖式下跌，判定为过拟合",
          "最终选定 K=4，簇规模 175 / 73 / 25 / 31"]:
    bullet(tf, t, size=12.5, first=t.startswith("轮廓系数"), space_after=6)


# =========================================================
# 10. 投保人聚类结果
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 10, "投保人聚类结果", "K = 4，轮廓系数 0.4609")
add_pic(s, "09_投保人聚类可视化.png", Inches(0.65), Inches(1.45), w=Inches(6.1), h=Inches(2.75))
add_pic(s, "08_投保人簇画像热力图.png", Inches(6.85), Inches(1.5), w=Inches(5.9), h=Inches(2.7))
tf = tb(s, Inches(0.75), Inches(4.3), Inches(5.9), Inches(0.4))
put(tf, "图9  PCA 二维投影下的投保人分群", size=12.5, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
tf = tb(s, Inches(6.95), Inches(4.3), Inches(5.8), Inches(0.4))
put(tf, "图8  簇画像热力图（相对全体 z-score 差）", size=12.5, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rows = [
    ["簇", "人数", "金额占比", "人均索赔次数", "涉及机构均值", "画像解读"],
    ["0", "175", "25.1%", "13.7", "3.1", "普通多数派：低频、分散就医"],
    ["1", "73", "74.1%", "95.6", "11.0", "高频高额型：疑似风险主体"],
    ["2", "25", "0.2%", "1.4", "1.1", "零星低额型：偶发小额"],
    ["3", "31", "0.6%", "1.3", "1.0", "单笔大额型：一次高额"],
]
table(s, Inches(0.75), Inches(4.78), Inches(11.85), rows, [0.06,0.08,0.11,0.15,0.15,0.45], fsize=12, row_h=Inches(0.36))


# =========================================================
# 11. 机构聚类结果
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 11, "医疗机构聚类结果", "K = 3，轮廓系数 0.3602")
add_pic(s, "12_机构聚类可视化.png", Inches(0.65), Inches(1.45), w=Inches(6.1), h=Inches(2.75))
add_pic(s, "11_机构簇画像热力图.png", Inches(6.85), Inches(1.5), w=Inches(5.9), h=Inches(2.7))
tf = tb(s, Inches(0.75), Inches(4.3), Inches(5.9), Inches(0.4))
put(tf, "图12  PCA 二维投影下的机构分群", size=12.5, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
tf = tb(s, Inches(6.95), Inches(4.3), Inches(5.8), Inches(0.4))
put(tf, "图11  机构簇画像热力图", size=12.5, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rows = [
    ["簇", "机构数", "金额占比", "人均索赔次数", "平均服务人数", "主要机构类型"],
    ["0", "258", "83.0%", "30.2", "3.9", "医师诊所 110 / 药房 25 / 用品供应商 19"],
    ["1", "148", "4.9%", "3.3", "1.4", "医师诊所 89 / 眼科视光 14 / 用品供应商 8"],
    ["2", "5", "12.2%", "235.2", "36.2", "医院 4 / 转运门诊 1"],
]
table(s, Inches(0.75), Inches(4.78), Inches(11.85), rows, [0.06,0.09,0.11,0.15,0.15,0.44], fsize=12, row_h=Inches(0.36))
tf = tb(s, Inches(0.75), Inches(6.3), Inches(11.85), Inches(0.55))
put(tf, "解读：簇 2 仅 5 家机构，却贡献 12.2% 的账单金额，人均服务 36.2 人、涉及诊断数达 6.4σ，"
        "全部为大型医院与转运门诊 —— 是典型的「服务规模离群」群体，优先进入人工核查。",
    size=12.5, color=GREY, first=True, space_after=0, line=1.35)


# =========================================================
# 12. 迁移分析
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 12, "类群迁移分析", "用全样本模型预测 H1 / H2，追踪行为突变")
tf = tb(s, Inches(0.75), Inches(1.42), Inches(11.85), Inches(0.5))
put(tf, "方法：分别用 H1、H2 的数据算特征，但都用「全样本训练出的同一个 K-Means 模型」predict，"
        "从而保证两个半年的簇标签天然同义，无需做易漂移的质心匹配。",
    size=13.5, color=NAVY, first=True, space_after=0, line=1.35)
add_pic(s, "13_类群迁移矩阵.png", Inches(0.7), Inches(2.25), w=Inches(6.3), h=Inches(2.6))
tf = tb(s, Inches(0.8), Inches(4.95), Inches(6.1), Inches(0.4))
put(tf, "图13  投保人上下半年簇归属迁移矩阵", size=12.5, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rows = [
    ["主体类型", "可比主体数", "低→高", "持续高风险", "高→低", "稳定正常"],
    ["投保人", "129", "5（3.9%）", "32", "19", "73"],
    ["医疗机构", "306", "0（0.0%）", "2", "2", "302"],
]
table(s, Inches(7.25), Inches(2.35), Inches(5.35), rows, [0.16,0.18,0.17,0.19,0.14,0.16], fsize=11.5, row_h=Inches(0.4))
rows2 = [
    ["迁移类型", "含义", "业务解读"],
    ["低 → 高", "正常 → 风险簇", "行为恶化，需重点回溯"],
    ["高 → 低", "风险 → 正常", "一次性异常或已回落"],
    ["持续高风险", "两期均在风险簇", "长期可疑，优先核查"],
    ["稳定正常", "两期均在正常簇", "可排除"],
]
table(s, Inches(7.25), Inches(4.15), Inches(5.35), rows2, [0.20,0.30,0.50], fsize=11, row_h=Inches(0.36))
tf = tb(s, Inches(7.25), Inches(6.05), Inches(5.35), Inches(0.8))
put(tf, "投保人层面有 5 人发生低→高迁移（3.9%），另有 19 人由高风险回落 —— "
        "迁移信号提供了时间维度证据，把「一直可疑」与「突然变可疑」区分开。",
    size=12, color=GREY, first=True, space_after=0, line=1.35)


# =========================================================
# 13. 疑似名单
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 13, "疑似欺诈主体名单", "风险分 = 个体 z-score 加权 + 簇加成，簇内归一 0~100")
add_pic(s, "14_疑似名单可视化.png", Inches(0.65), Inches(1.55), w=Inches(5.6), h=Inches(3.1))
rows = [
    ["优先级", "阈值", "投保人", "机构", "建议动作"],
    ["高优先级", "风险分 ≥ 80", "14", "2", "立即人工调阅病历与结算明细"],
    ["中优先级", "60 ≤ 风险分 < 80", "18", "0", "纳入季度重点核查名单"],
    ["一般", "风险分 < 60", "41", "3", "常规抽样复核"],
]
table(s, Inches(6.55), Inches(1.6), Inches(6.05), rows, [0.16,0.22,0.13,0.11,0.38], fsize=11.5, row_h=Inches(0.4))
tf = tb(s, Inches(6.55), Inches(3.42), Inches(6.05), Inches(0.4))
put(tf, "疑似投保人 TOP5", size=14, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rows2 = [
    ["投保人编号", "索赔次数", "账单总额", "风险分", "主要风险特征"],
    ["58100033373", "152", "5,460,758", "100.00", "涉及诊断数 3.0σ、索赔次数 3.0σ"],
    ["56900032723", "139", "5,189,256", "93.06", "涉及机构数 2.8σ、索赔次数 2.7σ"],
    ["13900011973", "139", "5,262,837", "92.82", "涉及机构数 2.8σ、索赔次数 2.7σ"],
    ["12300011316", "143", "5,632,530", "92.60", "涉及诊断数 2.8σ、索赔次数 2.8σ"],
    ["58800033583", "137", "4,965,310", "88.05", "索赔次数 2.6σ、涉及机构数 2.6σ"],
]
table(s, Inches(6.55), Inches(3.85), Inches(6.05), rows2, [0.22,0.13,0.19,0.13,0.33], fsize=10.5, row_h=Inches(0.34))
tf = tb(s, Inches(6.55), Inches(5.95), Inches(6.05), Inches(0.4))
put(tf, "疑似医疗机构 TOP3", size=14, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rows3 = [
    ["机构编号", "机构大类", "索赔次数", "风险分", "特征"],
    ["10023015819", "医院", "319", "100.00", "服务投保人数 10.3σ"],
    ["10023215939", "医院", "336", "91.83", "服务投保人数 8.4σ"],
    ["10022915785", "医院", "202", "35.68", "服务投保人数 7.5σ（已回落）"],
]
table(s, Inches(6.55), Inches(6.35), Inches(6.05), rows3, [0.22,0.13,0.14,0.13,0.38], fsize=10.5, row_h=Inches(0.32))
tf = tb(s, Inches(0.75), Inches(4.78), Inches(5.4), Inches(0.4))
put(tf, "图14  疑似名单风险分分布", size=12.5, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rect(s, Inches(0.75), Inches(5.25), Inches(5.5), Inches(1.5), fill=LIGHT)
rect(s, Inches(0.75), Inches(5.25), Inches(0.05), Inches(1.5), fill=CRIM)
tf = tb(s, Inches(1.0), Inches(5.4), Inches(5.1), Inches(1.25))
put(tf, "合计疑似主体 78 个", size=15, color=CRIM, bold=True, font=CN_H, first=True, space_after=5)
put(tf, "投保人 73 人（占活跃主体 24.0%，却占账单金额 74.1%）+ 医疗机构 5 家（占金额 12.2%）。"
        "名单已输出为可直接导入业务系统的 CSV。",
    size=12, color=INK, space_after=0, line=1.35)


# =========================================================
# 14. 模型评价
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 14, "模型评价与指标固化", "内部指标 + 业务可解释性 + 稳定性")
rows = [
    ["对象", "最优 K", "轮廓系数", "CH 指数", "DB 指数", "评估"],
    ["投保人", "4", "0.4609", "280.45", "0.7286", "簇结构中等偏强，业务含义可解释"],
    ["医疗机构", "3", "0.3602", "207.70", "0.9218", "簇结构中等偏强，服务规模区分显著"],
]
table(s, Inches(0.75), Inches(1.5), Inches(11.85), rows, [0.10,0.09,0.12,0.11,0.11,0.47], fsize=12, row_h=Inches(0.4))
tf = tb(s, Inches(0.75), Inches(2.75), Inches(11.85), Inches(0.4))
put(tf, "评价维度", size=16, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
evals = [
    ("内部一致性", "轮廓系数 0.4609（投保人）/ 0.3602（机构），显著高于单指标最优的随机分群；DB 指数在最优 K 处最低", TEAL),
    ("业务可解释", "每个簇都能用「频次 / 规模 / 集中度 / 时间」四句话讲清楚，且对应真实机构类型", GOLD),
    ("稳健性", "random_state=42、n_init=30 多次重启结果一致；迁移分析用全局模型规避簇序漂移", TEAL),
    ("可复现", "全流程 notebook 可一键重跑，清洗日志、选 K 指标、评估 JSON 全部落盘", GREY),
]
for i, (t, d_, col) in enumerate(evals):
    y = Inches(3.2) + i * Inches(0.85)
    rect(s, Inches(0.75), y, Inches(11.85), Inches(0.72), fill=LIGHT)
    rect(s, Inches(0.75), y, Inches(0.05), Inches(0.72), fill=col)
    tf = tb(s, Inches(1.0), y + Inches(0.1), Inches(2.3), Inches(0.5))
    put(tf, t, size=14, color=col, bold=True, font=CN_H, first=True, space_after=0)
    tf = tb(s, Inches(3.4), y + Inches(0.1), Inches(9.0), Inches(0.55))
    put(tf, d_, size=12.5, color=INK, first=True, space_after=0, line=1.3)
rect(s, Inches(0.75), Inches(6.72), Inches(11.85), Inches(0.05), fill=GOLD)


# =========================================================
# 15. 结论与建议
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 15, "结论与业务建议", "从「模型结果」到「可执行动作」")
tf = tb(s, Inches(0.75), Inches(1.45), Inches(5.8), Inches(0.4))
put(tf, "主要结论", size=16, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
concl = [
    "金额右偏 + 主体活跃度悬殊 → 聚类必须先做 log1p 变换并排除沉默主体，否则结论失真",
    "投保人最优 K=4：73 人属高频高额群，占用 24.0% 的活跃主体却消耗 74.1% 的账单金额",
    "机构最优 K=3：5 家机构人均服务 36.2 人、索赔次数 5.7σ，是服务规模离群群体",
    "半年迁移揭示 5 名投保人行为由正常转为高风险，具备明确的时间维度可疑性",
    "聚类不产出欺诈标签，但把 78 个主体从 704 个活跃主体中筛出并完成优先级排序",
]
for i, t in enumerate(concl):
    y = Inches(1.95) + i * Inches(0.95)
    rect(s, Inches(0.75), y, Inches(5.85), Inches(0.85), fill=LIGHT)
    rect(s, Inches(0.75), y, Inches(0.05), Inches(0.85), fill=NAVY)
    tf = tb(s, Inches(1.0), y + Inches(0.11), Inches(5.45), Inches(0.68))
    put(tf, f"{i+1}. {t}", size=12.5, color=INK, first=True, space_after=0, line=1.32)

tf = tb(s, Inches(6.95), Inches(1.45), Inches(5.65), Inches(0.4))
put(tf, "业务建议", size=16, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
recs = [
    ("立即核查（14 投保人 + 2 机构）", "调阅病历、结算明细与用药清单，核验「拆分就医 / 挂床 / 过度诊疗」", CRIM),
    ("季度重点名单（18 投保人）", "持续跟踪其就医频次与机构集中度，设定阈值自动预警", GOLD),
    ("对 5 家医院开展专项审查", "核验服务量与住院指征，重点关注跨地区集中转诊", CRIM),
    ("建立常态化监测模型", "每季度重跑一次，用类群迁移作为早期预警信号", TEAL),
    ("补充外部数据提升判别力", "接入疾病谱、医师资质与药品目录，补充「正常高费用」参照系", TEAL),
]
for i, (t, d_, col) in enumerate(recs):
    y = Inches(1.95) + i * Inches(0.95)
    rect(s, Inches(6.95), y, Inches(5.65), Inches(0.85), fill=WHITE, line=LINE)
    rect(s, Inches(6.95), y, Inches(0.05), Inches(0.85), fill=col)
    tf = tb(s, Inches(7.2), y + Inches(0.11), Inches(5.25), Inches(0.68))
    put(tf, t, size=13, color=col, bold=True, font=CN_H, first=True, space_after=3)
    put(tf, d_, size=11.5, color=GREY, space_after=0, line=1.28)


# =========================================================
# 16. 局限性 + 交付物
# =========================================================
s = prs.slides.add_slide(BLANK)
title_bar(s, 16, "局限性与交付物清单", "诚实的边界说明 + 完整可复现的成果")
tf = tb(s, Inches(0.75), Inches(1.45), Inches(5.8), Inches(0.4))
put(tf, "局限性说明", size=16, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
lims = [
    ("无监督不等于欺诈认定", "聚类刻画的是行为相似性，名单只能作为核查线索，不能作为处罚依据"),
    ("单年数据缺乏趋势外推", "仅 2001 一年，半年切分是年内对比，无法替代多年趋势建模"),
    ("未接入临床语义", "诊断编码未与病种严重程度关联，正常高费用与异常高费用仍需人工甄别"),
    ("机构簇 2 样本量小", "仅 5 家，结论为「离群信号」而非「稳定规律」，建议扩大观察期"),
]
for i, (t, d_) in enumerate(lims):
    y = Inches(1.95) + i * Inches(1.15)
    rect(s, Inches(0.75), y, Inches(5.85), Inches(1.05), fill=LIGHT)
    rect(s, Inches(0.75), y, Inches(0.05), Inches(1.05), fill=GOLD)
    tf = tb(s, Inches(1.0), y + Inches(0.12), Inches(5.45), Inches(0.85))
    put(tf, "▲ " + t, size=13, color=NAVY, bold=True, font=CN_H, first=True, space_after=4)
    put(tf, d_, size=11.5, color=GREY, space_after=0, line=1.3)

tf = tb(s, Inches(6.95), Inches(1.45), Inches(5.65), Inches(0.4))
put(tf, "交付物清单", size=16, color=NAVY, bold=True, font=CN_H, first=True, space_after=0)
rows = [
    ["交付物", "格式", "说明"],
    ["分析建模 notebook", "ipynb", "8 阶段全流程，含执行结果与图表"],
    ["项目报告", "docx + pdf", "27 页完整报告（LaTeX 撰写并渲染）"],
    ["项目汇报", "pptx + pdf", "16 页汇报演示文稿"],
    ["小组汇报稿", "docx + pdf", "四人分工讲稿，含问答预案"],
    ["图表输出", "14 张 PNG", "全部中文标签，可直接插入报告"],
    ["数据表输出", "14 个 CSV", "特征表、选 K 指标、簇画像、名单等"],
    ["评估指标", "JSON", "全量指标固化，便于二次校验"],
    ["清洗日志", "CSV", "7 条规则逐条留痕"],
]
table(s, Inches(6.95), Inches(1.95), Inches(5.65), rows, [0.36,0.20,0.44], fsize=11, row_h=Inches(0.36))
rect(s, Inches(6.95), Inches(5.65), Inches(5.65), Inches(1.15), fill=LIGHT)
rect(s, Inches(6.95), Inches(5.65), Inches(0.05), Inches(1.15), fill=TEAL)
tf = tb(s, Inches(7.2), Inches(5.8), Inches(5.25), Inches(0.95))
put(tf, "复现方式", size=13, color=TEAL, bold=True, font=CN_H, first=True, space_after=4)
put(tf, "随机种子 42、n_init=30；所有清洗与建模步骤在 notebook 中按序执行即可完整重现，"
        "并有同名 .py 脚本导出便于批量运行。",
    size=11.5, color=INK, space_after=0, line=1.3)


# =========================================================
# 17. 致谢
# =========================================================
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, H, fill=NAVY)
for cx, r, col in [(1.6, 2.2, RGBColor(0x14,0x3A,0x5E)), (12.2, 2.6, RGBColor(0x16,0x3A,0x60))]:
    rect(s, Inches(cx - r), Inches(3.5 - r), Inches(r*2), Inches(r*2), fill=col, shape=MSO_SHAPE.OVAL)
tf = tb(s, Inches(1.5), Inches(2.35), Inches(10.33), Inches(1.2), align=PP_ALIGN.CENTER)
put(tf, "谢 谢 聆 听", size=48, color=WHITE, bold=True, font=CN_H, first=True, space_after=0, align=PP_ALIGN.CENTER)
rect(s, Inches(6.17), Inches(3.62), Inches(1.0), Inches(0.045), fill=GOLD)
tf = tb(s, Inches(1.5), Inches(3.95), Inches(10.33), Inches(0.5), align=PP_ALIGN.CENTER)
put(tf, "敬请各位老师与同学批评指正", size=17, color=RGBColor(0xC9,0xD6,0xE4), first=True, space_after=0, align=PP_ALIGN.CENTER)
tf = tb(s, Inches(1.5), Inches(5.15), Inches(10.33), Inches(1.0), align=PP_ALIGN.CENTER)
put(tf, "23089056  孙琉屿      23089057  张伟杰      23089058  王显辰      23089059  熊佳毅",
    size=15, color=WHITE, first=True, space_after=8, align=PP_ALIGN.CENTER)
put(tf, "商务智能综合实训  ·  医疗保险金欺诈发现  ·  任务书 V1.0.0",
    size=12.5, color=RGBColor(0x9F,0xB4,0xC9), space_after=0, align=PP_ALIGN.CENTER)

prs.save(OUT)
print("PPTX 已生成：", OUT, "共", len(prs.slides.__iter__.__self__._sldIdLst), "页")
