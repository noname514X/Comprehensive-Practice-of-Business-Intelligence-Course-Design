"""用 Keynote 把 PPTX 导出为 PDF（macOS）。

为什么不用 LibreOffice：macOS 上的 LibreOffice headless 转换会把
中文渲染成空白字形。Keynote 导出能保证中文与图表正常显示。

用法：
    python src/export_ppt_pdf.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PPTX = ROOT / "输出" / "项目汇报.pptx"
PDF = ROOT / "输出" / "项目汇报.pdf"

SCRIPT = '''
with timeout of 900 seconds
    tell application "Keynote"
        activate
        set theDoc to open POSIX file "{pptx}"
        delay 2
        export theDoc to POSIX file "{pdf}" as PDF
        close theDoc saving no
    end tell
end timeout
'''


def main():
    if not PPTX.exists():
        raise SystemExit(f"未找到 PPTX: {PPTX}")
    if PDF.exists():
        PDF.unlink()
    script = SCRIPT.format(pptx=str(PPTX), pdf=str(PDF))
    r = subprocess.run(["osascript", "-e", script],
                       capture_output=True, text=True, timeout=960)
    if r.returncode != 0:
        print(r.stdout, r.stderr, file=sys.stderr)
        raise SystemExit(f"Keynote 导出失败（exit {r.returncode}）")
    if not PDF.exists():
        raise SystemExit("导出后未找到 PDF")
    print("=>", PDF)


if __name__ == "__main__":
    main()
