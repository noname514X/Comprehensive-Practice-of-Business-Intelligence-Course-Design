"""为 pandoc 生成的 docx 补上图注编号（“图 N　”前缀）。

背景：pandoc 把 LaTeX 的 `\\caption{...}` 转成 docx 的 `ImageCaption` 段落时，
**会丢掉 LaTeX 侧的自动编号**（Word 里只剩图题文字，没有“图 1”）。
本脚本按文档中 `ImageCaption` 段落的出现顺序，依次补上“图 N　”，
使其与 LaTeX 源版 PDF 的编号完全一致。

用法：
    python src/fix_docx_captions.py 输出/项目报告.docx
"""
import re
import sys
import zipfile
import shutil
from pathlib import Path

DOCX = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("输出/项目报告.docx")
CAPTION_STYLE = "ImageCaption"


def main():
    if not DOCX.exists():
        raise SystemExit(f"文件不存在: {DOCX}")

    tmp = DOCX.with_suffix(".tmp.docx")
    with zipfile.ZipFile(DOCX) as zin:
        names = zin.namelist()
        data = {n: zin.read(n) for n in names}

    xml = data["word/document.xml"].decode("utf-8")

    counter = [0]

    def fix_para(m):
        para = m.group(0)
        if f'w:pStyle w:val="{CAPTION_STYLE}"' not in para:
            return para
        # 已有编号则跳过（幂等）
        txt = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", para))
        if re.match(r"^\s*图\s*\d+", txt):
            return para
        counter[0] += 1
        label = f"图 {counter[0]}　"
        # 在该段落的第一个文本 run 前插入编号 run
        run = (f'<w:r><w:rPr><w:b/></w:rPr>'
               f'<w:t xml:space="preserve">{label}</w:t></w:r>')
        # 定位段落内第一个 <w:t 的所在 run
        idx = para.find("<w:t")
        if idx == -1:
            return para
        run_start = para.rfind("<w:r>", 0, idx)
        run_start = para.rfind("<w:r ", 0, idx) if run_start == -1 else run_start
        if run_start == -1:
            return para
        return para[:run_start] + run + para[run_start:]

    new_xml = re.sub(r"<w:p\b(?:(?!</w:p>).)*?</w:p>", fix_para, xml, flags=re.S)
    data["word/document.xml"] = new_xml.encode("utf-8")

    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for n in names:
            zout.writestr(n, data[n])
    shutil.move(str(tmp), str(DOCX))
    print(f"已为 {DOCX} 的 {counter[0]} 条图注补上编号")


if __name__ == "__main__":
    main()
