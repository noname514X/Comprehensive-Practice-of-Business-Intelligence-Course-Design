"""为 pandoc 生成的 docx 设置中文字体（东亚字体 + 拉丁字体），
确保在 Word / LibreOffice 中渲染时中文正常显示。"""
import re
import shutil
import sys
import zipfile
from pathlib import Path

CN = "Songti SC"          # 正文中文（宋体）
CN_SANS = "Heiti TC"      # 标题中文（黑体）
LATIN = "Times New Roman"


def patch_styles(xml: str) -> str:
    # 默认字体：eastAsia 指向中文字体，ascii/hAnsi 指向西文字体
    xml = xml.replace(
        '<w:rFonts w:asciiTheme="minorHAnsi" w:cstheme="minorBidi" '
        'w:eastAsiaTheme="minorHAnsi" w:hAnsiTheme="minorHAnsi" />',
        f'<w:rFonts w:ascii="{LATIN}" w:hAnsi="{LATIN}" w:eastAsia="{CN}" w:cs="{LATIN}" />')
    # 所有出现的 rFonts 都改为显式字体（移除 theme 属性，避免 LibreOffice 走主题西文字体）
    def fix(m):
        tag = m.group(0)
        ascii_f = re.search(r'w:ascii="([^"]*)"', tag)
        hansi_f = re.search(r'w:hAnsi="([^"]*)"', tag)
        latin = ascii_f.group(1) if ascii_f else LATIN
        # 若原字体是主题字体或空，统一用 LATIN
        if not ascii_f:
            latin = LATIN
        return (f'<w:rFonts w:ascii="{latin}" w:hAnsi="{hansi_f.group(1) if hansi_f else latin}" '
                f'w:eastAsia="{CN}" w:cs="{LATIN}" />')
    xml = re.sub(r'<w:rFonts[^>]*/>', fix, xml)
    return xml


def patch_document(xml: str) -> str:
    # 为每个 run 补上 eastAsia 字体，确保中文不走主题西文字体
    def fix(m):
        tag = m.group(0)
        ascii_f = re.search(r'w:ascii="([^"]*)"', tag)
        latin = ascii_f.group(1) if ascii_f else LATIN
        hansi_f = re.search(r'w:hAnsi="([^"]*)"', tag)
        return (f'<w:rFonts w:ascii="{latin}" w:hAnsi="{hansi_f.group(1) if hansi_f else latin}" '
                f'w:eastAsia="{CN}" w:cs="{LATIN}" />')
    xml = re.sub(r'<w:rFonts[^>]*/>', fix, xml)
    # 语言标记改为中文
    xml = xml.replace('w:eastAsia="en-US"', 'w:eastAsia="zh-CN"')
    xml = xml.replace('<w:lang w:bidi="ar-SA" w:eastAsia="zh-CN" w:val="en-US" />',
                      '<w:lang w:bidi="ar-SA" w:eastAsia="zh-CN" w:val="en-US" />')
    # 标题样式使用黑体
    return xml


def main(path: Path):
    tmp = path.with_suffix(".patch.docx")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                data = patch_styles(data.decode("utf-8")).encode("utf-8")
            elif item.filename == "word/document.xml":
                data = patch_document(data.decode("utf-8")).encode("utf-8")
            zout.writestr(item, data)
    shutil.move(tmp, path)
    print("字体已修补:", path)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
