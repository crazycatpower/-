"""下載 sources.xlsx 中「圖片已確認*／已確認有圖*」且網址為 .pdf 的來源 → pdfs/<id>.pdf
用法: pip install requests openpyxl ; python download_pdfs.py
（政府網站有時要求瀏覽器標頭，已帶 User-Agent；失敗的請手動下載後以 <id>.pdf 命名放進 pdfs/）
"""
import os, time, urllib.parse
from load_sources import load_sources
import requests
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "pdfs"); os.makedirs(out, exist_ok=True)
hdr = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124 Safari/537.36"}
for r in load_sources():
    url = r["網址"]
    if not (r["狀態"].startswith(("圖片已確認", "已確認有圖", "待確認"))) or not url.lower().endswith(".pdf"):
        continue
    if "低關聯" in r["狀態"]:
        continue
    dst = os.path.join(out, r["id"] + ".pdf")
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print("SKIP", r["id"]); continue
    try:
        u = urllib.parse.quote(url, safe=":/%?&=()+,;@~#")
        resp = requests.get(u, headers=hdr, timeout=90)
        resp.raise_for_status()
        if not resp.content.startswith(b"%PDF"):
            raise ValueError("不是 PDF")
        open(dst, "wb").write(resp.content)
        print("OK  ", r["id"], len(resp.content)//1024, "KB")
    except Exception as e:
        print("FAIL", r["id"], e, "→", url)
    time.sleep(1)
