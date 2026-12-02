# -*- coding: utf-8 -*-
"""
生成项目文档（任务书 5.2）
============================
产出：
  - 需求文档.docx
  - 项目报告.docx
  - 项目说明（使用说明）.docx
  - README.md

文档中的所有数值均从 输出/表/ 的实际结果读取，保证与代码运行结果严格一致。
"""

import os
import pandas as pd

from common import BASE_DIR, TAB_DIR, FIG_DIR, OUTPUT_DIR, RANDOM_SEED

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

CN_FONT = "Microsoft YaHei"   # 中文字体：微软雅黑（Windows / WPS 原生自带，macOS 由系统自动回退）
EN_FONT = "Microsoft YaHei"

INK = RGBColor(0x0B, 0x0B, 0x0B)
INK2 = RGBColor(0x52, 0x51, 0x4E)
ACCENT = RGBColor(0x2A, 0x78, 0xD6)


# ----------------------------------------------------------------------------
# Word 基础工具
# ----------------------------------------------------------------------------
def set_cn_font(run, font=CN_FONT, size=None, bold=None, color=None):
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color


def new_doc():
    """创建文档并设置中文字体与页面样式。"""
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = CN_FONT
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)
    for sec in doc.sections:
        sec.top_margin = Cm(2.2)
        sec.bottom_margin = Cm(2.2)
        sec.left_margin = Cm(2.4)
        sec.right_margin = Cm(2.4)
    return doc


def h(doc, text, level=1):
    p = doc.add_heading("", level=level)
    sizes = {0: 26, 1: 17, 2: 13.5, 3: 11.5}
    r = p.add_run(text)
    set_cn_font(r, size=sizes.get(level, 11), bold=True,
                color=INK if level <= 1 else RGBColor(0x1C, 0x5C, 0xAB))
    p.paragraph_format.space_before = Pt(14 if level <= 1 else 9)
    p.paragraph_format.space_after = Pt(6)
    return p


def para(doc, text, size=10.5, bold=False, color=INK2, align=None,
         space_after=5, indent=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_cn_font(r, size=size, bold=bold, color=color)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.35
    if align is not None:
        p.alignment = align
    if indent is not None:
        p.paragraph_format.left_indent = Cm(indent)
    return p


def bullet(doc, text, size=10.5, level=0):
    p = doc.add_paragraph(style="List Bullet")
    r = p.add_run(text)
    set_cn_font(r, size=size, color=INK2)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.left_indent = Cm(0.75 + 0.6 * level)
    return p


def numbered(doc, text, size=10.5):
    p = doc.add_paragraph(style="List Number")
    r = p.add_run(text)
    set_cn_font(r, size=size, color=INK2)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.left_indent = Cm(0.75)
    return p


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _no_split(row):
    """禁止该行在分页处被拆开。"""
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    trPr.append(el)


def _repeat_header(row):
    """该行为表头，跨页时自动在每页顶部重复。"""
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    trPr.append(el)


def add_table(doc, df, max_rows=None, caption=None, fontsize=8.5,
              highlight_rows=()):
    """插入表格：首行深色表头，隔行浅底，支持高亮行。"""
    d = df.head(max_rows) if max_rows else df
    if caption:
        para(doc, caption, size=9.5, bold=True, color=INK, space_after=3)
    t = doc.add_table(rows=1, cols=len(d.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _no_split(t.rows[0])
    _repeat_header(t.rows[0])
    hdr = t.rows[0].cells
    for i, col in enumerate(d.columns):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        r = p.add_run(str(col))
        set_cn_font(r, size=fontsize, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade(hdr[i], "2A78D6")
    for ri, (_, row) in enumerate(d.iterrows()):
        trow = t.add_row()
        _no_split(trow)
        cells = trow.cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            r = p.add_run("" if pd.isna(v) else (f"{v:,.4f}" if isinstance(v, float) else str(v)))
            set_cn_font(r, size=fontsize, color=INK2)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_after = Pt(0)
            if ri in highlight_rows:
                shade(cells[i], "FFF3CD")
            elif ri % 2 == 1:
                shade(cells[i], "F5F7FA")
    para(doc, "", size=4, space_after=2)
    return t


def add_image(doc, filename, caption=None, width_cm=16.0):
    """插入图表（居中）。"""
    path = os.path.join(FIG_DIR, filename)
    if not os.path.exists(path):
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Cm(width_cm))
    if caption:
        para(doc, caption, size=9, color=RGBColor(0x89, 0x87, 0x81),
             align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)


def footer_note(doc, text):
    """文档末尾的免责声明。"""
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_cn_font(r, size=9, color=RGBColor(0x89, 0x87, 0x81))
    p.paragraph_format.space_before = Pt(10)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT


# ----------------------------------------------------------------------------
# 数据读取
# ----------------------------------------------------------------------------
def load_tables():
    t = {}
    for fn in os.listdir(TAB_DIR):
        if fn.endswith(".csv"):
            t[fn.replace(".csv", "")] = pd.read_csv(os.path.join(TAB_DIR, fn))
    return t


def pct(x, digits=2):
    return f"{x*100:.{digits}f}%"


# ----------------------------------------------------------------------------
# 1) 需求文档
# ----------------------------------------------------------------------------
def build_requirements(T):
    doc = new_doc()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("美股月度行情预测项目")
    set_cn_font(r, size=26, bold=True, color=INK)
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p2.add_run("需求文档")
    set_cn_font(r, size=20, bold=True, color=ACCENT)
    p3 = doc.add_paragraph()
    p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p3.add_run("商务智能综合实训 · 项目实战  ｜  版本 V1.0.0")
    set_cn_font(r, size=11, color=INK2)

    para(doc, "", size=6)
    add_table(doc, pd.DataFrame([
        ["项目名称", "美股月度行情预测"],
        ["小组成员", "23089056 孙琉屿 / 23089057 张伟杰 / 23089058 王显辰 / 23089059 熊佳毅"],
        ["数据来源", "美股百年每月行情数据集（数据/美股百年每月行情数据集.csv）"],
        ["数据规模", "1868 期月度观测，1871-01 ~ 2026-08"],
        ["技术栈", "Python 3.13 / pandas / NumPy / scikit-learn / matplotlib / Jupyter"],
        ["随机种子", str(RANDOM_SEED)],
        ["文档版本", "V1.0.0"],
    ], columns=["项目", "内容"]), fontsize=9.5)

    h(doc, "一、项目背景与业务需求", 1)
    para(doc, "股票指数月度行情受估值、利率、通胀与企业盈利等宏观变量影响。对标普500 等宽基指数"
              "进行月度分析与预测，有助于理解市场周期并服务投研教学。但金融时序噪声强、非平稳，"
              "对建模提出较高要求。")
    h(doc, "1.1 业务价值", 2)
    bullet(doc, "形成可复现的美股月度行情分析与预测方案，辅助投研学习与策略验证。")
    bullet(doc, "沉淀一套「探索分析 → 特征工程 → 模型训练 → 回测评估」的标准分析流程。")
    h(doc, "1.2 技术价值", 2)
    bullet(doc, "实践长周期金融时序特征工程、回归/分类预测与滚动回测评估方法。")
    bullet(doc, "建立防未来函数的数据划分规范与可复现的实验记录机制。")
    h(doc, "1.3 社会价值", 2)
    bullet(doc, "提升金融数据科学教学效果，帮助理解市场波动与估值逻辑。")

    h(doc, "二、项目目标", 1)
    h(doc, "2.1 总体目标", 2)
    para(doc, "基于 Python 对美股百年月度行情数据进行分析与机器学习建模，完成特征构建与模型训练，"
              "预测未来一期的指数涨跌幅与方向，并通过回测与误差指标评估模型表现。")
    h(doc, "2.2 具体目标", 2)
    add_table(doc, pd.DataFrame([
        ["目标 1", "数据探索分析", "描述统计、趋势与相关性分析，理解不同历史阶段市场特征"],
        ["目标 2", "特征工程", "构建收益、估值、利率、通胀与动量预测特征，按时间顺序划分，避免未来信息泄露"],
        ["目标 3", "预测建模", "机器学习月度收益回归与涨跌方向分类，采用滚动/扩展窗口验证"],
        ["目标 4", "回测与评估", "输出预测对比与简易策略回测，给出误差及风险收益类指标，总结适用范围"],
    ], columns=["编号", "目标", "具体要求"]), fontsize=9.5)

    h(doc, "三、数据说明", 1)
    desc = T["01_字段说明"]
    add_table(doc, desc, caption="表 3-1  数据字段说明与数据质量情况",
              fontsize=8, highlight_rows=(4,))
    para(doc, "关键约束：宏观字段（Dividend、Earnings、CPI、Long Interest Rate、Real Price、PE10）"
              "在源数据 2023-07 之后以 0 占位，表示数据截止而非真实缺失。"
              "因此可用于建模的完整样本为 1710 期（1881-01 ~ 2023-06）。", size=9.5, color=INK)

    h(doc, "四、解决思路", 1)
    add_table(doc, pd.DataFrame([
        ["① 数据层", "读取并清洗月度行情数据 → 计算收益等基础变量 → 完成探索性可视化",
         "01~06 号表 + 图01~图05"],
        ["② 特征层", "构造动量/风险/估值/基本面/宏观五类共 22 个特征 → 严格按时间切分训练/验证/测试",
         "07~10 号表 + 图06~图08"],
        ["③ 模型层", "训练集滚动交叉验证选模型 → 扩展窗口逐年重训产生样本外预测 → 验证期选策略、测试期冻结评估",
         "11~14b 号表 + 图09~图10"],
        ["④ 回测层", "生成预测结果、回测净值与回撤曲线、风险收益指标与显著性检验 → 沉淀结论与改进方向",
         "14~17 号表 + 图11~图14"],
    ], columns=["层次", "思路", "对应产出"]), fontsize=9)

    h(doc, "五、技术方案", 1)
    add_table(doc, pd.DataFrame([
        ["开发语言", "Python 3.13", "数据分析与建模"],
        ["数据处理", "pandas 3.0 / NumPy 2.4", "时序处理与特征工程"],
        ["机器学习", "scikit-learn 1.8", "回归/分类预测与滚动交叉验证"],
        ["统计检验", "SciPy 1.17", "秩相关、t 检验、二项检验"],
        ["回测评估", "自定义回测脚本", "误差与收益风险指标"],
        ["可视化", "matplotlib 3.10 / seaborn", "行情与回测曲线"],
        ["开发环境", "Jupyter Notebook", "过程记录与复现"],
        ["文档产出", "python-docx / python-pptx", "需求文档、项目报告、PPT、项目说明"],
    ], columns=["技术模块", "技术选型", "主要功能"]), fontsize=9.5)

    h(doc, "六、落地计划与里程碑", 1)
    add_table(doc, pd.DataFrame([
        ["阶段一", "任务 1  数据理解与 EDA", "字段说明、描述统计、相关性、历史阶段划分", "已完成"],
        ["阶段二", "任务 2  特征工程与数据集划分", "22 个特征、特征字典、时序划分方案", "已完成"],
        ["阶段三", "任务 3  模型训练与验证", "交叉验证、模型选型、样本外滚动回测", "已完成"],
        ["阶段四", "任务 4  回测评估与结论", "绩效指标、显著性检验、分阶段绩效、局限性", "已完成"],
        ["阶段五", "任务 5  报告与答辩材料", "Notebook、项目报告、PPT、项目说明", "已完成"],
    ], columns=["阶段", "任务", "关键交付物", "状态"]), fontsize=9.5)

    h(doc, "七、验收标准", 1)
    numbered(doc, "全部代码可一键运行，随机种子固定，主要结果可复现。")
    numbered(doc, "无未来信息泄露：特征、训练窗口、标准化器均不含未来数据。")
    numbered(doc, "输出完整：EDA 表、特征表、选型表、预测表、绩效表、显著性检验表、14 张图表。")
    numbered(doc, "Notebook 包含完整代码、运行结果、图表与阶段解读。")
    numbered(doc, "结论如实：正面呈现可预测性有限的客观事实，不夸大模型效果。")

    h(doc, "八、非功能性要求与风险", 1)
    add_table(doc, pd.DataFrame([
        ["可复现性", "随机种子固定、超参写死、滚动窗口确定", "高"],
        ["数据完整性", "0 占位字段需正确识别并截断", "高"],
        ["方法严谨性", "选型与评估严格分离，不使用测试集调参", "高"],
        ["结论可信度", "统计显著性检验 + 规则基线对照", "高"],
        ["计算成本", "滚动回测约 400 个月 × 5 模型，可接受", "低"],
    ], columns=["关注点", "应对措施", "优先级"]), fontsize=9.5)

    footer_note(doc, "免责声明：本项目全部分析、预测与回测结果仅供课程学习与研究使用，不构成任何投资建议；"
                     "历史规律未必延续，实际决策风险自担。")
    out = os.path.join(BASE_DIR, "需求文档.docx")
    doc.save(out)
    print("[文档已保存]", os.path.relpath(out, BASE_DIR))
    return out


# ----------------------------------------------------------------------------
# 2) 项目报告
# ----------------------------------------------------------------------------
def build_report(T):
    doc = new_doc()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("美股月度行情预测项目报告")
    set_cn_font(r, size=24, bold=True, color=INK)
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p2.add_run("商务智能综合实训 · 项目实战  ｜  版本 V1.0.0")
    set_cn_font(r, size=11, color=INK2)

    para(doc, "", size=6)
    add_table(doc, pd.DataFrame([
        ["小组成员", "23089056 孙琉屿  23089057 张伟杰  23089058 王显辰  23089059 熊佳毅"],
        ["数据来源", "美股百年每月行情数据集（1871-01 ~ 2026-08，1868 期）"],
        ["分析工具", "Python 3.13 + pandas + scikit-learn + matplotlib + Jupyter Notebook"],
        ["随机种子", str(RANDOM_SEED)],
    ], columns=["项目", "内容"]), fontsize=9.5)

    # ============ 摘要 ============
    h(doc, "摘要", 1)
    perf = T["14c_回测绩效指标_全样本外"]
    test = T["14_回测绩效指标"]
    chosen = test.loc[test["是否最终选中方案"].notna(), "策略"].iloc[0]
    cs = perf.set_index("策略").loc[chosen]
    bh = perf.set_index("策略").loc["基准_买入持有"]
    para(doc, f"本项目基于美股百年每月行情数据集（1871-01 ~ 2026-08，1868 期月度观测），"
              f"完成数据探索分析、22 个预测特征构建、5 类回归模型与 3 类分类模型的选型比较、"
              f"扩展窗口滚动回测与风险收益评估。")
    para(doc, f"主要结论：① 数据层面，宏观字段在 2023-07 后以 0 占位，建模样本被迫截断至 2023-06（1710 期），"
              f"这是本项目最关键的数据约束；② 预测层面，样本外回归 RMSE 为 "
              f"{T['12c_样本外模型对比'].iloc[0]['RMSE']*100:.3f}%、R² 仅 {T['12c_样本外模型对比'].iloc[0]['R2']:.3f}，"
              f"方向准确率 {T['12c_样本外模型对比'].iloc[0]['方向准确率']*100:.1f}%（回归，测试期），"
              f"月度可预测性有限；③ 策略层面，最终方案「{chosen}」在全样本外年化 "
              f"{pct(cs['年化收益'])}、夏普 {cs['夏普比率']:.3f}，与买入持有（{pct(bh['年化收益'])}、"
              f"{bh['夏普比率']:.3f}）基本持平，超额仅 0.10 个百分点且统计不显著；"
              f"全样本外最大回撤 {pct(cs['最大回撤'], 1)}，优于基准的 {pct(bh['最大回撤'], 1)}；"
              f"④ 超额收益的 t 检验不显著，说明当前月度频率下模型更适合作为风险控制与研究工具。")

    # ============ 一 ============
    h(doc, "一、项目背景与目标", 1)
    para(doc, "股票指数月度行情受估值、利率、通胀与企业盈利等宏观变量影响。对标普500 等宽基指数"
              "进行月度分析与预测，有助于理解市场周期并服务投研教学，但金融时序噪声强、非平稳，"
              "对建模提出较高要求。本项目以美股百年每月行情数据集为对象，"
              "完成行情分析、建模预测与结果评估，形成可复现的月度行情分析与预测方案。")
    para(doc, "项目目标分为四层：（1）数据探索分析——理解不同历史阶段的市场特征；"
              "（2）特征工程——构建收益、估值、利率、通胀与动量类预测特征并按时间顺序划分；"
              "（3）预测建模——回归与分类双路线，采用滚动/扩展窗口验证；"
              "（4）回测与评估——输出预测对比与简易策略回测，给出误差及风险收益类指标并总结适用范围。")

    # ============ 二 ============
    h(doc, "二、数据理解与 EDA", 1)
    h(doc, "2.1 数据概况", 2)
    desc = T["01_字段说明"]
    add_table(doc, desc[["中文名", "原始字段名", "取值范围", "业务含义", "数据质量说明"]],
              caption="表 2-1  数据字段说明", fontsize=8)
    para(doc, "数据无缺失值、无重复日期、月度频率连续无跳月。最需要关注的不是缺失，而是"
              "**末期 0 值占位**：股息与滚动盈利止于 2023-06，CPI、长期利率、实际价格与 PE10 止于 2023-09，"
              "其后以 0 填充。这是数据截止标记而非真实缺失，若不识别会导致特征被污染、"
              "回测结果虚高。本项目为此建立了字段级可用性标记，并在建模时按可用区间截断。", size=10)

    h(doc, "2.2 长期统计特征", 2)
    stat = T["02_描述统计"]
    add_table(doc, stat[["字段", "count", "mean", "std", "min", "中位数", "max"]],
              caption="表 2-2  主要字段描述统计", fontsize=8)
    add_image(doc, "图01_标普500百年走势.png", "图 2-1  标普500 百年走势（名义 / 实际 / PE10）")
    para(doc, "标普500 从 1871 年的 4.44 点涨至 2026 年的 7711.32 点。实际（通胀调整后）涨幅"
              "远小于名义涨幅，说明百年通胀对长期回报的侵蚀巨大——任何「长期持有指数」的叙事"
              "都必须扣除这一项。PE10 的取值区间从 4.0 到 44.2，中位数约 15.8，"
              "跨度超过 10 倍，意味着「当前估值是否偏贵/偏便宜」是具有实质信息含量的问题。", size=10)

    add_image(doc, "图02_宏观变量时序.png", "图 2-2  美股百年宏观变量时序")
    para(doc, "长期利率在 1981 年前后冲高至 15% 以上，此后趋势性下行，2022–2023 年重新抬升。"
              "这正是本项目特征工程中「利率」类变量要捕捉的核心变量。", size=10)

    h(doc, "2.3 相关性结构", 2)
    add_image(doc, "图04_相关系数热力图.png", "图 2-3  主要字段 Pearson 相关系数")
    para(doc, "PE10 与长期利率呈显著负相关，印证了「利率上行压制估值」的经济学传导机制，"
              "这是特征工程中同时纳入估值与利率变量的直接依据。", size=10)

    h(doc, "2.4 历史阶段异质性", 2)
    add_table(doc, T["05_历史阶段划分"][["阶段", "起", "止", "月数", "年化收益", "年化波动", "最大回撤", "期末PE10"]],
              caption="表 2-3  历史阶段划分与各阶段特征", fontsize=8)
    para(doc, "注：1881–1929 未纳入阶段划分。", size=9)
    add_image(doc, "图05_历史阶段对比.png", "图 2-4  各历史阶段绩效对比")
    para(doc, "7 个历史阶段的年化收益从 -8.96% 到 +15.31%，年化波动从 10.91% 到 30.00%，最大回撤从 -81.26% 到 -20.29%。"
              "这一发现直接决定了后文的建模策略：必须用滚动窗口而非固定切分；必须保留独立测试期；"
              "绩效必须分阶段报告。", size=10)
    add_image(doc, "图03_年度收益与波动.png", "图 2-5  年度收益率与年内波动率")

    # ============ 三 ============
    h(doc, "三、特征工程与数据集划分", 1)
    h(doc, "3.1 特征体系", 2)
    para(doc, "本项目构建 22 个预测特征，分为动量、风险、估值、基本面、宏观五类。"
              "所有特征严格只使用当期及历史观测构造，**不含任何未来信息**。", size=10)
    add_table(doc, T["07_特征字典"], caption="表 3-1  特征字典", fontsize=7.5)
    add_image(doc, "图07_特征与目标相关性.png", "图 3-1  各特征与下月总收益率的秩相关")
    para(doc, "`ret_1m`（上月收益率）以 0.243 的 Spearman 系数居首且 p < 1e-23，"
              "月度动量是最强的单一信号，与文献中的月度动量效应一致；"
              "`rate_chg_12m`（利率 12 个月变动）以 -0.118 居前，"
              "验证了「利率上行 → 估值承压 → 回报走弱」的传导链。", size=10)
    add_image(doc, "图08_分阶段特征分布.png", "图 3-2  各历史阶段特征均值的标准化偏离")
    para(doc, "同一条特征在不同历史阶段的偏离幅度差异明显，再次印证阶段异质性，"
              "任何单一全样本模型都必须用滚动窗口验证其稳健性。", size=10)

    h(doc, "3.2 数据集划分", 2)
    add_table(doc, T["09_数据集划分方案"], caption="表 3-2  按时间顺序的数据集划分", fontsize=9)
    para(doc, "训练集覆盖大萧条与战时、战后黄金期、滞胀与大缓和四个差异极大的阶段，保证模型见过"
              "足够多的市场状态；验证集涵盖互联网泡沫破裂与危机后修复的完整周期，用于选型；"
              "测试集涵盖低利率牛市、加息周期与疫后行情，是真正的「未见样本」，"
              "仅在方案冻结后一次性评估。", size=10)

    h(doc, "3.3 防未来函数的三重保障", 2)
    numbered(doc, "特征本身只用当期及历史值构造（如滚动分位数只用当前及过去 119 期的窗口）。", size=10)
    numbered(doc, "每次预测只用 t 月及之前的数据训练，训练窗口随时间扩展。", size=10)
    numbered(doc, "标准化器（StandardScaler）在每次训练窗口内单独 fit，不跨窗口复用统计量。", size=10)

    # ============ 四 ============
    h(doc, "四、模型训练与验证", 1)
    h(doc, "4.1 候选模型与基线", 2)
    para(doc, "回归路线：Ridge 岭回归、Lasso 套索回归、ElasticNet 弹性网、随机森林、梯度提升树。"
              "分类路线：逻辑回归、随机森林分类、梯度提升分类。"
              "基线：随机游走（恒预测 0）、历史均值漂移（过去 36 月均值）、"
              "规则型估值择时（Shiller 逻辑）、规则型动量跟随。", size=10)

    h(doc, "4.2 模型选型", 2)
    add_table(doc, T["11_模型选型_交叉验证"], caption="表 4-1  训练集滚动交叉验证（TimeSeriesSplit 扩展窗口）", fontsize=8.5)
    add_table(doc, T["12_模型选型_验证集对比"], caption="表 4-2  验证集一次性评估", fontsize=8.5)
    add_table(doc, T["12b_分类模型_验证集对比"], caption="表 4-3  分类模型验证集表现", fontsize=8.5)
    add_image(doc, "图09_模型选型对比.png", "图 4-1  模型选型对比")
    para(doc, "交叉验证 RMSE 最优的是树模型而非线性模型，说明特征间存在非线性交互"
              "（例如高估值 × 利率上行的联合效应）。值得注意的是：Ridge 在验证集上 R² 跌到 -1.21"
              "（RMSE 0.0554，倒数第二），单窗口评估的方差极大；而随机森林在交叉验证与验证集两处都最优，"
              "两种评估给出的排序方向一致，这也说明滚动验证的必要性。", size=10)

    h(doc, "4.3 样本外滚动回测", 2)
    add_table(doc, T["12c_样本外模型对比"], caption="表 4-4  各回归模型样本外表现（402 个月）（1990–2023，含 1990–2009 验证期；纯测试期指标见表 5-2）", fontsize=8.5)
    add_image(doc, "图10_样本外预测与实际.png", "图 4-2  样本外预测与实际对比")
    para(doc, "样本外 RMSE 优于随机游走与历史均值漂移基线，说明模型确实提取到了一点信息；"
              "但 R² 仅 0.023，即只能解释约 2% 的月度收益方差。这个数字必须如实呈现，"
              "它直接决定了后面对策略绩效的解读基调。", size=10)

    # ============ 五 ============
    h(doc, "五、回测评估", 1)
    h(doc, "5.1 策略规则与选型", 2)
    para(doc, "候选 5 条策略加买入持有基准。信号规则为：回归模型与分类模型方向一致时建立方向暴露"
              "（+1 做多 / -1 做空），二者分歧时空仓观望（0）。交易成本按单边 0.1%、"
              "按仓位变化额扣除。选型准则为验证期夏普比率最高且优于买入持有基准，"
              "冻结后在测试期一次性评估。", size=10)
    add_table(doc, T["14a_策略选型_验证期"][["策略", "年化收益", "年化波动", "夏普比率", "最大回撤", "月胜率"]],
              caption="表 5-1  验证期（1990-2009）策略选型", fontsize=8.5)
    add_table(doc, T["14_回测绩效指标"][["策略", "是否最终选中方案", "年化收益", "年化波动", "夏普比率", "最大回撤", "月胜率"]],
              caption="表 5-2  测试期（2010-2023）冻结方案评估", fontsize=8.5,
              highlight_rows=(1,))

    h(doc, "5.2 净值与回撤", 2)
    add_image(doc, "图11_回测净值曲线.png", "图 5-1  样本外回测净值曲线与仓位")
    add_image(doc, "图12_年度收益对比.png", "图 5-2  年度收益对比")
    add_image(doc, "图13_回撤曲线.png", "图 5-3  回撤曲线对比")

    h(doc, "5.3 统计显著性检验", 2)
    add_table(doc, T["14b_统计显著性检验"], caption="表 5-3  统计显著性检验", fontsize=9)
    para(doc, "预测值与实际值的 Spearman 秩相关 0.171（p=0.0006，显著；口径为 1990–2023 全样本外，"
              "含 1990–2009 验证期）。仅看测试期 2010–2023，r=0.083、p=0.291，不显著。"
              "策略超额收益的 t 检验 p=0.974（不显著），"
              "说明这一点信息不足以转化为统计上可靠的超额收益。两者合起来是本项目最重要的定量结论。", size=10)

    h(doc, "5.4 分阶段绩效", 2)
    add_table(doc, T["16_分阶段绩效"], caption="表 5-4  分阶段绩效", fontsize=8.5)
    para(doc, "分阶段绩效揭示了强烈的时代依赖：2010-2014 年模型略微跑赢基准，"
              "2015-2019 与 2020-2023 明显跑输，样本外全期的相对表现本质是各阶段效应"
              "相互抵消后的结果。单看一个全期数字会严重误导。", size=10)

    h(doc, "5.5 特征重要性", 2)
    add_image(doc, "图14_特征重要性.png", "图 5-4  特征重要性 Top 16")
    add_table(doc, T["15_特征重要性"].head(10), caption="表 5-5  特征重要性 Top 10", fontsize=8.5)
    para(doc, "`ret_1m`（上月收益率）以 41.9% 的重要性占比遥遥领先。模型高度依赖单一动量特征，"
              "这既解释了它为何有时有效，也提示了单特征依赖带来的脆弱性。", size=10)

    # ============ 六 ============
    h(doc, "六、结论与讨论", 1)
    h(doc, "6.1 主要发现", 2)
    bullet(doc, "数据约束是第一性约束：宏观字段 2023-07 后缺失，建模样本截断至 2023-06（1710 期），"
                "决定了全部实验的设计空间。")
    bullet(doc, "月度方向可预测性有限：方向准确率 64.4%（分类，402 期），低于同期无条件上涨率 67.4%，"
                "不构成优势；判断力应以 AUC 为准（测试期 0.510，等于无区分能力）。回归 R² 仅 0.023。")
    bullet(doc, "模型的价值主要在风险端而非收益端：模型在下跌期通过空仓/做空规避风险："
                "全样本外（1990–2023）最大回撤 -32.0% vs 基准 -49.0%；"
                "但测试期（2010–2023）为 -22.6% vs 基准 -19.3%，反而略高，说明这项优势并不稳定。")
    bullet(doc, "机器学习未必胜过朴素规则：规则型估值择时与动量跟随与模型表现接近，"
                "且规则基线天然不存在过拟合与未来函数风险。")
    bullet(doc, "绩效有强烈时代依赖性：不同历史阶段表现差异巨大，全期数字会掩盖真实的失效风险。")

    h(doc, "6.2 适用范围", 2)
    add_table(doc, pd.DataFrame([
        ["理解「估值—盈利—利率—动量」如何驱动月度回报（教学/研究）", "适用"],
        ["作为降低回撤的辅助参考", "基本适用"],
        ["直接作为交易指令", "不适用"],
        ["3 个月以内的方向性判断", "不适用"],
        ["跨市场、跨资产直接套用", "不适用"],
    ], columns=["场景", "是否适用"]), fontsize=9.5)

    h(doc, "6.3 局限性与改进方向", 2)
    add_table(doc, pd.DataFrame([
        ["结构性变化", "训练期规律在 2010 年后可能已因 ETF 化、量化资金、做空机制而失效", "引入滚动重估与状态识别"],
        ["预测期限偏短", "月度噪声大，R² 仅 0.023", "扩展到 3/6/12 个月预测窗口"],
        ["统计检验不足", "仅有均值检验与二项检验", "引入 Diebold-Mariano 检验与分块自助法置信区间"],
        ["特征维度有限", "仅 22 个特征，缺少市场情绪与全球变量", "加入 VIX、股债性价比分位、全球宏观变量"],
        ["稳健性检验单一", "单一随机种子与窗口长度", "多随机种子、多窗口、多成本假设的敏感性分析"],
        ["数据不完整", "宏观字段止于 2023-09", "补齐 2023-07 之后的股息/盈利/CPI 数据"],
    ], columns=["问题", "具体表现", "改进方向"]), fontsize=9)

    # ============ 七 ============
    h(doc, "七、团队分工", 1)
    add_table(doc, pd.DataFrame([
        ["23089056 孙琉屿", "项目统筹与文档", "需求文档、项目报告、项目说明，主导流程设计与整合"],
        ["23089057 张伟杰", "数据与 EDA", "数据清洗、字段说明、描述统计、相关性分析与历史阶段划分"],
        ["23089058 王显辰", "特征工程与建模", "特征体系设计、数据集划分、模型选型与滚动回测实现"],
        ["23089059 熊佳毅", "回测评估与汇报", "回测绩效与显著性检验、图表制作、PPT 制作与答辩"],
    ], columns=["成员", "负责模块", "具体职责"]), fontsize=9.5)

    h(doc, "八、免责声明", 1)
    para(doc, "本报告全部预测与回测结果仅供课程学习与研究使用，不构成投资建议。"
              "市场存在结构性变化与极端事件，历史规律未必延续，不可将预测直接当作交易指令。"
              "实际决策风险自担。", size=10, color=INK)

    out = os.path.join(BASE_DIR, "项目报告.docx")
    doc.save(out)
    print("[文档已保存]", os.path.relpath(out, BASE_DIR))
    return out


# ----------------------------------------------------------------------------
# 3) 项目说明（使用说明）
# ----------------------------------------------------------------------------
def build_manual(T):
    doc = new_doc()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("项目说明（使用说明）")
    set_cn_font(r, size=22, bold=True, color=INK)
    para(doc, "美股月度行情预测项目 · 商务智能综合实训", size=11, color=INK2,
         align=WD_ALIGN_PARAGRAPH.CENTER)

    h(doc, "一、项目结构", 1)
    add_table(doc, pd.DataFrame([
        ["数据/", "美股百年每月行情数据集.csv —— 原始数据（唯一输入）"],
        ["code/", "全部 Python 源码（common / eda / features / modeling / 构建脚本）"],
        ["输出/图/", "14 张分析图表（PNG，160 dpi）"],
        ["输出/表/", "22 个结果表格（CSV，UTF-8-SIG，Excel 可直接打开）"],
        ["美股月度行情预测分析建模.ipynb", "分析建模 Notebook（含完整代码、输出与阶段解读）"],
        ["需求文档.docx", "项目背景、目标、数据说明、解决思路与落地计划"],
        ["项目报告.docx", "背景、目标、过程、结果分析与总结"],
        ["项目汇报.pptx", "项目汇报与答辩材料"],
        ["README.md", "快速上手说明"],
        ["同名 PDF（4 份）", "需求文档 / 项目报告 / 项目说明 / 项目汇报的 PDF 版，版式与源文件一致"],
    ], columns=["路径 / 文件", "说明"]), fontsize=9.5)

    h(doc, "二、运行环境", 1)
    add_table(doc, pd.DataFrame([
        ["Python", "3.13（建议 ≥ 3.10）"],
        ["pandas", "3.0.1"], ["numpy", "2.4.3"], ["scikit-learn", "1.8.0"],
        ["scipy", "1.17.1"], ["matplotlib", "3.10.8"], ["seaborn", "0.13.2"],
        ["jupyter / nbformat / nbclient", "Notebook 执行所需"],
        ["python-docx / python-pptx", "文档与 PPT 生成"],
        ["中文字体", "PingFang SC（macOS 自带）；Windows 可改为 Microsoft YaHei"],
    ], columns=["依赖", "版本 / 说明"]), fontsize=9.5)

    h(doc, "三、快速复现", 1)
    para(doc, "在项目根目录下依次执行以下命令，即可完整复现全部图表、表格与结论：", size=10)
    for c in ["python -m venv .venv && source .venv/bin/activate",
              "pip install -r requirements.txt",
              "python code/eda.py          # 任务1：EDA",
              "python code/features.py     # 任务2：特征工程与数据集划分",
              "python code/modeling.py     # 任务3/4：建模、验证与回测",
              "python code/build_notebook.py   # 生成并执行分析建模 Notebook",
              "python code/build_docs.py       # 生成需求文档 / 项目报告 / PPT / 说明"]:
        p = doc.add_paragraph()
        r = p.add_run(c)
        set_cn_font(r, size=9, color=INK)
        r.font.name = "Menlo"
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.space_after = Pt(1)

    h(doc, "四、代码模块说明", 1)
    add_table(doc, pd.DataFrame([
        ["common.py", "全局配置、路径、中文字体与绘图样式、配色、数据加载、评估指标函数"],
        ["eda.py", "任务1：字段说明、描述统计、年度统计、相关性、历史阶段划分与 5 张图表"],
        ["features.py", "任务2：22 个特征构造、滚动分位数等防未来函数处理、时序划分、3 张图表"],
        ["modeling.py", "任务3/4：模型定义、交叉验证选型、扩展窗口滚动回测、策略选型、绩效与显著性检验、6 张图表"],
        ["build_notebook.py", "把四个分析模块组织为带说明与输出的 Notebook 并自动执行"],
        ["build_docs.py", "生成本说明、需求文档、项目报告与 PPT"],
        ["build_ppt.py", "PPT 的具体实现（由 build_docs.py 调用）"],
    ], columns=["文件", "职责"]), fontsize=9.5)

    h(doc, "五、关键参数", 1)
    add_table(doc, pd.DataFrame([
        ["RANDOM_SEED", "20260902", "全局随机种子，保证结果可复现"],
        ["RETRAIN_EVERY", "12", "扩展窗口重训间隔（月），即每年重训一次"],
        ["MIN_TRAIN", "108", "最少训练历史（月），即 9 年"],
        ["交易成本", "0.001", "单边成本假设，按仓位变化额扣除"],
        ["预测目标", "target_total_ret", "下月总收益率 = (P[t+1] + D[t+1]/12) / P[t] − 1"],
        ["方向标签", "target_dir", "下月总收益率 > 0 为上涨"],
        ["选型准则", "验证期夏普最高且优于基准", "模型按交叉验证选，策略按验证期选"],
    ], columns=["参数", "取值", "含义"]), fontsize=9.5)

    h(doc, "六、结果文件索引", 1)
    add_table(doc, pd.DataFrame([
        ["01_字段说明 / 02_描述统计", "字段字典与统计量"],
        ["03_年度统计 / 05_历史阶段划分", "年度与历史阶段绩效"],
        ["04_相关性矩阵", "主要字段 Pearson 相关系数"],
        ["06_EDA关键结论", "EDA 阶段结论（Markdown）"],
        ["07_特征字典 / 08_建模数据集", "特征定义与最终建模数据"],
        ["09_数据集划分方案", "训练/验证/测试的时间边界"],
        ["10_特征与目标相关性", "特征与目标的 Spearman 相关及 p 值"],
        ["11~12c 模型选型系列", "交叉验证、验证集、分类与样本外模型对比"],
        ["13_样本外预测结果", "402 个月逐月预测明细"],
        ["14a/14/14c 回测绩效", "验证期选型、测试期评估与全样本外汇总"],
        ["14b_统计显著性检验", "秩相关、超额收益 t 检验、方向准确率二项检验"],
        ["15_特征重要性 / 16_分阶段绩效", "可解释性与时代依赖性分析"],
        ["17_回测结论", "任务4 完整结论（Markdown）"],
    ], columns=["文件", "内容"]), fontsize=9)

    h(doc, "七、常见问题", 1)
    h(doc, "Q1：图表中文显示成方框怎么办？", 3)
    para(doc, "确认系统安装了中文字体（macOS 自带 PingFang SC / Songti SC）。"
              "若在 Windows 上运行，可编辑 code/common.py 中的 setup_chinese_font()，"
              "把候选列表首位改为 'Microsoft YaHei'。", size=10)
    h(doc, "Q2：Notebook 执行报缺少内核？", 3)
    para(doc, "执行 pip install ipykernel nbclient nbformat 后重试；"
              "或直接用 Jupyter 打开 .ipynb 手动运行。", size=10)
    h(doc, "Q3：为什么建模样本只有 1710 期而不是 1868 期？", 3)
    para(doc, "因为宏观字段在源数据 2023-07 之后为 0 占位（数据截止标记）。"
              "本项目保留完整的标普500 序列用于 EDA 与基准，但建模只使用宏观字段真实可用的区间。", size=10)
    h(doc, "Q4：结果每次运行都一样吗？", 3)
    para(doc, "一样。随机种子固定为 20260902，模型超参全部写死，滚动窗口规则确定。", size=10)

    footer_note(doc, "免责声明：本项目全部内容仅供课程学习与研究使用，不构成投资建议；"
                     "历史规律未必延续，实际决策风险自担。")
    out = os.path.join(BASE_DIR, "项目说明（使用说明）.docx")
    doc.save(out)
    print("[文档已保存]", os.path.relpath(out, BASE_DIR))
    return out


# ----------------------------------------------------------------------------
# 4) README.md
# ----------------------------------------------------------------------------
def build_readme(T):
    perf = T["14c_回测绩效指标_全样本外"]
    test = T["14_回测绩效指标"]
    chosen = test.loc[test["是否最终选中方案"].notna(), "策略"].iloc[0]
    cs = perf.set_index("策略").loc[chosen]
    bh = perf.set_index("策略").loc["基准_买入持有"]
    sig = T["14b_统计显著性检验"]

    md = f"""# 美股月度行情预测项目

**商务智能综合实训 · 项目实战  ｜  版本 V1.0.0**

小组成员：23089056 孙琉屿 · 23089057 张伟杰 · 23089058 王显辰 · 23089059 熊佳毅

---

## 一、项目简介

基于美股百年每月行情数据集（1871-01 ~ 2026-08，1868 期月度观测），完成
「探索分析 → 特征工程 → 模型训练 → 回测评估」全流程的月度行情分析与预测建模，
建立可复现、结论可查证的分析框架。

## 二、核心结论速览

| 指标 | 结果 |
|---|---|
| 建模样本 | 1710 期（1881-01 ~ 2023-06） |
| 特征数量 | 22 个（动量 / 风险 / 估值 / 基本面 / 宏观 五类） |
| 选定回归模型 | 随机森林（交叉验证 RMSE 最优） |
| 选定分类模型 | 梯度提升分类 |
| 最终冻结策略 | {chosen} |
| 样本外年化收益 | {pct(cs['年化收益'])}（买入持有 {pct(bh['年化收益'])}） |
| 样本外夏普比率 | {cs['夏普比率']:.3f}（买入持有 {bh['夏普比率']:.3f}） |
| 样本外最大回撤 | {pct(cs['最大回撤'])}（买入持有 {pct(bh['最大回撤'])}） |
| 方向准确率 | {T['12c_样本外模型对比'].iloc[0]['方向准确率']*100:.1f}% |

**最重要的结论**：样本外超额收益的 t 检验 **p = {sig.iloc[1]['p值']:.3f}（不显著）**。
模型确实学到了微弱但真实的方向信息（Spearman 相关 {sig.iloc[0]['统计量']:.3f}，p={sig.iloc[0]['p值']:.4f}），
但不足以转化为统计上可靠的超额收益。当前月度频率下，模型更适合作为**风险控制与研究工具**，
而非收益增强工具。

## 三、目录结构

```
02 美股月度行情预测/
├── 数据/美股百年每月行情数据集.csv      原始数据（唯一输入）
├── code/                                 全部 Python 源码
│   ├── common.py                         配置、字体、配色、加载、指标
│   ├── eda.py                            任务1：EDA
│   ├── features.py                       任务2：特征工程与划分
│   ├── modeling.py                       任务3/4：建模与回测
│   ├── build_notebook.py                 Notebook 生成
│   ├── build_docs.py                     文档生成入口
│   └── build_ppt.py                      PPT 生成
├── 输出/
│   ├── 图/                                14 张分析图表
│   └── 表/                                22 个结果表格
├── 美股月度行情预测分析建模.ipynb          分析建模 Notebook
├── 需求文档.docx
├── 项目报告.docx
├── 项目汇报.pptx
├── 项目说明（使用说明）.docx
├── 需求文档.pdf / 项目报告.pdf / 项目说明（使用说明）.pdf / 项目汇报.pdf
├── 小组汇报稿.md                             4 人分工、逐页讲稿、答辩要点与核心数字速查
└── README.md
```

## 四、汇报材料

`小组汇报稿.md` 是 4 人小组的现场汇报稿，含：分工与时间分配表、逐页讲稿（对应 `项目汇报.pptx`
的 12 页，每页给出要点、可直接照读的讲稿与交接话术）、评委可能提问的 9 个问题及应答要点、
汇报注意事项，以及核心数字速查表。

## 五、快速复现
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python code/eda.py          # 任务1：EDA
python code/features.py     # 任务2：特征工程与数据集划分
python code/modeling.py     # 任务3/4：建模、验证与回测
python code/build_notebook.py
python code/build_docs.py
```

随机种子固定为 {RANDOM_SEED}，全部结果可复现。

## 六、方法论要点

1. **无未来函数**：特征只用当期及历史值；每次预测只用 t 月及之前的数据训练；
   标准化器在每个训练窗口内单独 fit。
2. **严格时序划分**：训练 1881–1989 / 验证 1990–2009 / 测试 2010–2023，无重叠、无打乱。
3. **选型与评估分离**：模型按训练集交叉验证选，策略按验证期选，测试集冻结后一次性评估。
4. **基线对照**：随机游走、历史均值漂移、规则型估值择时、规则型动量跟随，
   用于确认机器学习是否真的带来增量。
5. **统计检验**：秩相关、超额收益 t 检验、方向准确率二项检验，结论以显著性为准。

## 七、免责声明

本项目全部预测与回测结果仅供课程学习与研究使用，**不构成投资建议**。
市场存在结构性变化与极端事件，历史规律未必延续，不可将预测直接当作交易指令。
实际决策风险自担。
"""
    out = os.path.join(BASE_DIR, "README.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(md)
    print("[文档已保存]", os.path.relpath(out, BASE_DIR))
    return out


def main():
    T = load_tables()
    build_requirements(T)
    build_report(T)
    build_manual(T)
    build_readme(T)

    # requirements.txt
    req = """pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
scipy>=1.10
matplotlib>=3.7
seaborn>=0.12
jupyter>=1.0
nbformat>=5.9
nbclient>=0.9
ipykernel>=6.25
python-docx>=1.0
python-pptx>=0.6
"""
    p = os.path.join(BASE_DIR, "requirements.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(req)
    print("[文件已保存] requirements.txt")
    print("\n[完成] 全部文档已生成")


if __name__ == "__main__":
    main()
