# -*- coding: utf-8 -*-
"""把 outputs/汇报.pptx 转成 outputs/汇报.pdf（soffice --headless）。

macOS 上 LibreOffice 默认读不到系统 CJK 字体（.ttc 集合），会渲染成方框；
本脚本临时生成一份 fontconfig 配置，把中文字体目录显式加入并做别名，
再以独立 profile 调用 soffice 转换。

用法：.venv/bin/python analysis/src/make_ppt_pdf.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PPTX = ROOT / "outputs" / "汇报.pptx"
OUT = ROOT / "outputs" / "汇报.pdf"

FONTS_CONF = """<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
  <dir>/System/Library/Fonts</dir>
  <dir>/System/Library/Fonts/Supplemental</dir>
  <dir>/Library/Fonts</dir>
  <dir prefix="xdg">fonts</dir>
  <cachedir>{cachedir}</cachedir>
  <match target="pattern">
    <test qual="any" name="family"><string>sans-serif</string></test>
    <edit name="family" mode="append" binding="same"><string>PingFang SC</string></edit>
  </match>
  <match target="pattern">
    <test qual="any" name="family"><string>serif</string></test>
    <edit name="family" mode="append" binding="same"><string>Songti SC</string></edit>
  </match>
</fontconfig>
"""


def main() -> int:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        print("未找到 soffice")
        return 1
    if not PPTX.exists():
        print("缺少", PPTX)
        return 1

    tmp = Path(tempfile.mkdtemp(prefix="lo_ppt_"))
    cfg_dir = tmp / "fontcfg"
    cache_dir = tmp / "fontcache"
    profile = tmp / "profile"
    cfg_dir.mkdir()
    cache_dir.mkdir()
    conf = cfg_dir / "fonts.conf"
    conf.write_text(FONTS_CONF.format(cachedir=cache_dir), encoding="utf-8")

    env = dict(os.environ)
    env["FONTCONFIG_FILE"] = str(conf)
    env["FONTCONFIG_PATH"] = str(cfg_dir)

    cmd = [soffice, f"-env:UserInstallation=file://{profile}",
           "--headless", "--convert-to", "pdf", "--outdir", str(tmp), str(PPTX)]
    print("运行:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=420)
    produced = tmp / (PPTX.stem + ".pdf")
    if not produced.exists():
        print("转换失败:\n", r.stdout[-2000:], "\n", r.stderr[-2000:])
        return 1

    shutil.copy(produced, OUT)
    shutil.rmtree(tmp, ignore_errors=True)

    # ---- 校验
    try:
        import pymupdf
        d = pymupdf.open(OUT)
        sizes = {(round(p.rect.width), round(p.rect.height)) for p in d}
        txt = "".join(p.get_text() for p in d)
        cjk_fonts = set()
        for p in d:
            for f in p.get_fonts():
                if any(k in f[3] for k in ("Songti", "Hei", "PingFang", "Hiragino",
                                           "ArialUnicode")):
                    cjk_fonts.add(f[3].split("+")[-1])
        print(f"已生成: {OUT}  ({len(d)} 页, {OUT.stat().st_size/1024:.0f} KB)")
        print(f"  页面尺寸: {sizes}  宽高比 {960/540:.4f}")
        print(f"  中文字体已嵌入: {sorted(cjk_fonts)[:6]}")
        for probe in ["中短期电力资源负荷预测", "3.30%", "0.869", "1.47%",
                      "汇报", "rest_ratio", "2021-09-01"]:
            print(f"  {'OK ' if probe in txt else 'MISS'} 含 {probe!r}")
        # 逐页文本量检查（防止某页整页丢字）
        for i, p in enumerate(d, 1):
            n = len(p.get_text().strip())
            if n < 30:
                print(f"  WARN p{i:02d} 文本仅 {n} 字符")
    except ImportError:
        print("已生成:", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
