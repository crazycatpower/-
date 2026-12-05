"""抽出 pdfs/*.pdf 的圖片，產生與你 _抽圖 相同欄位的清單，供人工標註。
輸出: extracted/<id>/img-<頁>-<序>.jpg 與 extracted/圖片清單.csv
 - 略過短邊 < 200px（圖示、logo）
 - 同一份內以 dHash 去重；並與 ../ext_images 及 官方PDF/_抽圖 內既有圖比對，已用過的標「重複(v10已用)」不匯出
用法: pip install pymupdf pillow ; python extract_pdf_images.py
"""
import csv, glob, io, os
from load_sources import load_sources
import fitz
from PIL import Image
here = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(here, "pdfs"); dst = os.path.join(here, "extracted_v12")
os.makedirs(dst, exist_ok=True)
MIN = 200
NEW = "kh_news_1150210 kh_news_1120825 kh_case_205557 kh_aerial_205595 kh_aerial_205538 kh_aerial_article kh_crane_warning tc_formwork_1195920 tc_scaffold_1197104 kh_roof_cases_205321 kh_roof_case_205605 mom_sg_2022_annexb".split()  # kh_major_106 另跑

def dhash(im, n=8):
    g = im.convert("L").resize((n + 1, n))
    px = list(g.getdata()); bits = 0
    for y in range(n):
        for x in range(n):
            bits = (bits << 1) | (px[y * (n + 1) + x] > px[y * (n + 1) + x + 1])
    return bits

def near(h, pool, tol=4):
    return any(bin(h ^ p).count("1") <= tol for p in pool)

known = set()
refs = glob.glob(os.path.join(here, "..", "ext_images", "*.jpg")) + \
       glob.glob(os.path.join(here, "..", "..", "..", "官方PDF", "_抽圖", "0*", "*.jpg"))
for p in refs:
    try: known.add(dhash(Image.open(p)))
    except Exception: pass
refs2 = glob.glob(os.path.join(here, "extracted", "*", "*.jpg"))
for p in refs2:
    try: known.add(dhash(Image.open(p)))
    except Exception: pass
print("既有參考圖", len(known))

src_info = {r["id"]: r for r in load_sources()}
rows = []; stat = []
for f in sorted(glob.glob(os.path.join(src, "*.pdf"))):
    id_ = os.path.splitext(os.path.basename(f))[0]
    if id_ not in NEW: continue
    od = os.path.join(dst, id_); os.makedirs(od, exist_ok=True)
    info = src_info.get(id_, {})
    doc = fitz.open(f); seen = set(); kept = dup = small = 0
    for pno, page in enumerate(doc, 1):
        text = " ".join(page.get_text().split())[:200]
        for n, im in enumerate(page.get_images(full=True), 1):
            try:
                pix = fitz.Pixmap(doc, im[0])
                if pix.n - pix.alpha >= 4: pix = fitz.Pixmap(fitz.csRGB, pix)
                img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            except Exception:
                continue
            if min(img.size) < MIN: small += 1; continue
            h = dhash(img)
            if near(h, seen): dup += 1; continue
            seen.add(h)
            if near(h, known): dup += 1; continue
            name = f"img-{pno:03d}-{n:02d}.jpg"
            img.save(os.path.join(od, name), quality=92)
            rows.append([f"{id_}/{name}", pno, img.width, img.height, "", info.get("對應項次", ""), "",
                         id_ + ".pdf", info.get("名稱", ""), text]); kept += 1
    stat.append((id_, len(doc), kept, dup, small)); print(id_, "頁", len(doc), "保留", kept, "重複", dup, "過小", small)
with open(os.path.join(dst, "圖片清單.csv"), "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["檔名", "PDF頁碼", "寬", "高", "是否保留(請填Y/N)", "對應規範項次", "標註(合規/違規)", "來源PDF", "來源單位", "該頁文字(參考)"])
    w.writerows(rows)
print("共", len(rows), "張 →", os.path.join(dst, "圖片清單.csv"))
