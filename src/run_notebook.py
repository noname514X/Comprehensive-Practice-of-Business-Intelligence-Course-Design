"""从 .ipynb 提取代码并以脚本方式运行（无头），用于快速验证与生成产物。"""
import sys, nbformat
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
nb = nbformat.read(ROOT / "医疗保险金欺诈发现_分析建模.ipynb", as_version=4)
src = "\n\n".join(c.source for c in nb.cells if c.cell_type == "code")
(ROOT / "src" / "_run.py").write_text(src)
print("cells:", len(nb.cells))
