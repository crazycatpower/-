# -*- coding: utf-8 -*-
"""
v11 重新分割：只分 train / val（取消 test_external）。

把 finetune_data_v11 目前的 train + val + test_external 合併成一個池子（159 張原圖），再依「項次×合規/違規」
分層抽樣出 val。規則：
  - 以原圖為單位；val 只放原圖（不增強、不複製）；train 放原圖 + 增強 + 缺失複製 2 份。
  - 同一來源頁（ext/ext2：來源代碼+PDF 頁碼；real：案件代碼）整組進同一邊。
  - web 14 張全放 train（無合規樣本、來源與授權相同）。
  - 只有 3 張以下的格子（1.03合規、1.05合規、1.06違規、1.07合規）整格留在 train。
  - 新增 ext2 的 28 張中，約 5 張進 val。
  - 原本在 val / test_external 的圖若被分進 train，需要補增強圖與 YOLO 清單（要在 safety-bot 環境執行）。

用法：python resplit_v11.py --dry   只印分配結果；python resplit_v11.py   正式寫檔
（舊的三個檔會先搬到 finetune_data_v11/_old_split/）
"""
import argparse, json, random, re, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path
import openpyxl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "_v10_build"))
import build_finetune_dataset_v8 as v8      # noqa: E402
import build_finetune_dataset_v10 as v10    # noqa: E402
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

D = ROOT / "finetune_data_v11"
AUG_DIR = ROOT / "uploads" / "augmented_v11"
OVERSAMPLE = 2
SEED = 42
# (項次, 是否違規) -> val 目標張數
QUOTA = {(1, True): 11, (1, False): 5, (2, True): 1, (2, False): 2, (3, True): 1,
         (4, True): 3, (4, False): 2, (7, True): 1, (8, True): 1, (8, False): 1}
RARE = {(3, False), (5, False), (6, True), (7, False)}
EXT2_VAL_MAX = 5


def nm(p): return str(p).replace("\\", "/").split("/")[-1]
def base_of(img): return re.sub(r"__aug\d+", "", nm(img).rsplit(".", 1)[0])


def sheet(path, name=None):
    ws = (openpyxl.load_workbook(path, data_only=True)[name] if name else openpyxl.load_workbook(path, data_only=True).active)
    d = defaultdict(set)
    for r in ws.iter_rows(values_only=True):
        if r and r[0] and r[1] == 1 and isinstance(r[2], int) and 1 <= r[2] <= 8:
            d[nm(r[0])].add((r[2], r[4] != "符合規定"))
    return d


def group_key(b, src):
    if src in ("real", "val"):
        return "real:" + "_".join(b.split("_")[:2])
    m = re.match(r"^(.*)_p(\d+)_", b)
    return f"{src.replace('ext_test', 'ext')}:{m.group(1)}_p{m.group(2)}" if m else f"{src}:{b}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); args = ap.parse_args()
    old = D / "_old_split"
    srcdir = old if (old / "train.jsonl").exists() else D          # 重跑時從備份讀，結果可重現
    rows = {n: v8.read_jsonl(srcdir / f"{n}.jsonl") for n in ("train", "val", "test_external")}
    S = {"real": sheet(ROOT / "答案.xlsx"), "ext": sheet(ROOT / "external_data/外部來源_答案.xlsx", "工作表1"),
         "new": sheet(ROOT / "external_data/第1類_v1_答案.xlsx", "工作表1")}
    pool = {}
    for fn, rs in rows.items():
        for e in rs:
            b = base_of(e["image"])
            src = e.get("source") or "val"
            p = pool.setdefault(b, {"src": {"val": "real", "aug": "real", "ext_test": "ext"}.get(src, src), "rows": [], "from": fn})
            p["rows"].append(e)
    for b, p in pool.items():
        key = {"real": "real", "ext": "ext", "ext2": "new"}.get(p["src"])
        p["cells"] = set(S[key].get(b + ".jpg", set())) if key else set()
        p["group"] = group_key(b, p["src"])
    print("池子原圖", len(pool), dict(Counter(p["src"] for p in pool.values())))

    groups = defaultdict(list)
    for b, p in pool.items():
        groups[p["group"]].append(b)
    rng = random.Random(SEED)
    order = list(groups); rng.shuffle(order)
    order.sort(key=lambda g: 0 if g.startswith("ext2:") else 1)       # ext2 先抽，才抽得到
    remain = dict(QUOTA); val = set(); n_ext2 = 0
    for g in order:
        bs = groups[g]
        if any(pool[b]["src"] == "web" for b in bs):
            continue
        cells = Counter(c for b in bs for c in pool[b]["cells"])
        if any(c in RARE for c in cells):
            continue
        if not cells or any(remain.get(c, 0) < n for c, n in cells.items() if c not in RARE and c in QUOTA) \
           or any(c not in QUOTA for c in cells):
            continue
        k2 = sum(pool[b]["src"] == "ext2" for b in bs)
        if n_ext2 + k2 > EXT2_VAL_MAX:
            continue
        val.update(bs); n_ext2 += k2
        for c, n in cells.items(): remain[c] -= n
        if all(v <= 0 for v in remain.values()): break
    train = [b for b in pool if b not in val]
    print(f"val 原圖 {len(val)}（ext2 {n_ext2}）；train 原圖 {len(train)}")
    print("各格 val 達成／目標：", {f"1.0{c[0]}{'違' if c[1] else '合'}": f"{QUOTA[c]-remain[c]}/{QUOTA[c]}" for c in sorted(QUOTA)})
    tot = Counter(c for p in pool.values() for c in p["cells"])
    print("各格 train 剩餘：", {f"1.0{c[0]}{'違' if c[1] else '合'}": tot[c] - (QUOTA.get(c, 0) - remain.get(c, 0)) for c in sorted(tot)})
    print("val 來源：", dict(Counter(pool[b]["src"] for b in val)))

    # ---- 組出 jsonl ----
    cache = {}
    for p in (ROOT / "finetune_data_v10/yolo_cache.json", D / "yolo_cache.json"):
        if p.exists(): cache.update(json.loads(p.read_text(encoding="utf-8")))
    yolo = None; need_aug = need_yolo = 0

    def block_for(path):
        nonlocal yolo, need_yolo
        key = v10.rel(path)
        if key not in cache:
            need_yolo += 1
            if args.dry: return "[dry]"
            yolo = yolo or v8.Yolo(); cache[key] = yolo.block(path)
        return cache[key]

    def ex(path, resp, src):
        return {"image": v10.rel(path), "prompt": f"{v8.PROMPT_PREFIX}\n\n{block_for(path)}", "response": resp, "source": src}

    out_train, out_val = [], []
    for b in sorted(pool):
        p = pool[b]; rs = p["rows"]
        orig = next(e for e in rs if "__aug" not in e["image"])
        resp = orig["response"]; comp = json.loads(resp)["compliant"]; src = p["src"]
        if b in val:
            out_val.append(dict(orig, source=src)); continue
        paths = sorted({e["image"] for e in rs})
        if not any("__aug" in x for x in paths):                     # 來自 val / test_external，沒有增強圖
            o = ROOT / orig["image"]
            for k in range(v10.AUG_PER_IMAGE):
                dst = AUG_DIR / f"{o.stem}__aug{k}.jpg"
                need_aug += 1
                if not args.dry:
                    AUG_DIR.mkdir(parents=True, exist_ok=True)
                    if not dst.exists(): v10.augment_v10(o, dst, v10.seeded(f"{o.stem}#{k}"))
                paths.append(v10.rel(dst))
        for x in paths:
            e0 = next((e for e in rs if e["image"] == x), None)
            row = dict(e0, source=(src if e0.get("source") in (None, "ext_test") else e0["source"])) if e0 else ex(ROOT / x, resp, "aug")
            out_train += [row] * (1 if comp else OVERSAMPLE)
    random.Random(SEED).shuffle(out_train)
    print(f"需新增增強圖 {need_aug} 張、YOLO {need_yolo} 張" + ("（dry：未執行）" if args.dry else ""))

    def summ(rs):
        rr = [json.loads(e["response"]) for e in rs]
        return {"rows": len(rs), "unique_images": len({e["image"] for e in rs}), "compliant": sum(r["compliant"] for r in rr),
                "violation": sum(not r["compliant"] for r in rr), "by_source": dict(Counter(e.get("source") for e in rs)),
                "top_findings": Counter(f"{f['item']}｜{f['result']}" for r in rr for f in r["findings"]).most_common(20)}
    st = {"train": summ(out_train), "val": summ(out_val)}
    for k, v in st.items():
        print(f"{k:6s} rows={v['rows']:4d} 圖={v['unique_images']:4d} 合規={v['compliant']:4d} 缺失={v['violation']:4d} {v['by_source']}")
    if args.dry:
        print("(--dry：沒有寫任何檔案)"); return
    old.mkdir(exist_ok=True)
    for n in ("train", "val", "test_external"):
        if not (old / f"{n}.jsonl").exists() and (D / f"{n}.jsonl").exists():
            shutil.move(str(D / f"{n}.jsonl"), str(old / f"{n}.jsonl"))
    for n, rs in (("train", out_train), ("val", out_val)):
        with open(D / f"{n}.jsonl", "w", encoding="utf-8") as f:
            for e in rs: f.write(json.dumps(e, ensure_ascii=False) + "\n")
    (D / "yolo_cache.json").write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    (D / "stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    import csv
    with open(D / "split.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "split", "source", "group", "cells"])
        for b in sorted(pool):
            w.writerow([b, "val" if b in val else "train", pool[b]["src"], pool[b]["group"],
                        ";".join(f"1.0{c[0]}{'違' if c[1] else '合'}" for c in sorted(pool[b]["cells"]))])
    miss = [e["image"] for e in out_train + out_val if not (ROOT / e["image"]).exists()]
    print("圖片檢查：", f"有 {len(miss)} 列引用的圖檔不存在" if miss else "全部都在")
    print("完成。分割清單在", D / "split.csv")


if __name__ == "__main__":
    main()
