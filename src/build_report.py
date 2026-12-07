"""构建《项目报告》的三个产物：LaTeX 源版 PDF、DOCX、PDF。

用法（在项目根目录执行）：
    python src/build_report.py

产物：
    输出/项目报告_LaTeX源版.pdf   —— XeLaTeX 直接编译的排版版本
    输出/项目报告.docx             —— pandoc LaTeX→DOCX
    输出/项目报告.pdf              —— pandoc DOCX→PDF（XeLaTeX 模板）

关键约定（均为踩坑后固化）：
1. **表格列类型**：`tabularx` 的列格式里不能出现自定义列类型 `Y`
   （pandoc 不认识，会静默丢弃整张表），一律写 `>{\\RaggedRight\\arraybackslash}X`。
2. **行内数学**：pandoc 会把 `$...$` 转成 OMML，在非 Word 阅读器里读成空白；
   正文一律使用 Unicode 纯文本（→ σ ≥ 等），LaTeX 与 DOCX 两边都能正常显示。
3. **章节编号**：LaTeX 侧由 `\\section` 自动编号；DOCX 侧用 pandoc 的
   `--number-sections`，使两侧的"第 N 章"引用口径一致。
4. **选 K 指标表**：由 `src/gen_k_tables.py` 从 `输出/表/*选K指标.csv` 生成，
   不手抄，避免文档与结果漂移。
5. **XeLaTeX 必须在干净目录编译**：复用旧 `.aux`/`.log` 会造成假阳性错误。
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "输出"

TEX = SRC / "report.tex"
DOCX = OUT / "项目报告.docx"
PDF = OUT / "项目报告.pdf"
PDF_TEX = OUT / "项目报告_LaTeX源版.pdf"


def run(cmd, cwd=None):
    print("$", " ".join(str(c) for c in cmd))
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-4000:])
        print(r.stderr[-4000:], file=sys.stderr)
        raise SystemExit(f"命令失败（exit {r.returncode}）")
    return r


def build_latex_pdf():
    """XeLaTeX 直接编译 LaTeX 源版 PDF。图片路径是相对项目根目录的，
    因此必须在根目录执行，且输出到干净的临时目录。"""
    with tempfile.TemporaryDirectory(prefix="lt_report_") as tmp:
        # 连续编译两遍，让目录与交叉引用稳定
        for i in range(2):
            run(["xelatex", "-interaction=nonstopmode",
                 f"-output-directory={tmp}", str(TEX)], cwd=ROOT)
        shutil.copy(Path(tmp) / "report.pdf", PDF_TEX)
    print("=>", PDF_TEX)


def build_docx():
    """LaTeX → DOCX。--number-sections 让标题带编号，与 LaTeX 侧一致。"""
    run(["pandoc", str(TEX), "-o", str(DOCX),
         "--resource-path=.", "--number-sections"])
    run(["python3", str(SRC / "fix_docx_fonts.py"), str(DOCX)])
    run(["python3", str(SRC / "fix_docx_widths.py"), str(DOCX)])
    # pandoc 会丢掉 LaTeX 侧的图注自动编号，这里补回“图 N”前缀
    run(["python3", str(SRC / "fix_docx_captions.py"), str(DOCX)])
    print("=>", DOCX)


def build_pdf_from_docx():
    """DOCX → PDF。不用 LibreOffice（macOS 上会把中文渲染为空白）。"""
    run(["pandoc", str(DOCX), "-o", str(PDF),
         "--pdf-engine=xelatex", f"--template={SRC / 'pandoc_cjk.yaml'}",
         "-V", "papersize=a4", "-V", "geometry:margin=2.2cm"])
    print("=>", PDF)


def main():
    # 先刷新选 K 指标表（从产物 CSV 读取，保证与结果一致）
    run(["python3", str(SRC / "gen_k_tables.py"), "--write"])
    build_latex_pdf()
    build_docx()
    build_pdf_from_docx()


if __name__ == "__main__":
    main()
