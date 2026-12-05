# -*- coding: utf-8 -*-
"""
v12 = v11（目前的 train/val 不動）+ 新增 27 張（第1類_v2_答案.xlsx，來源：高雄/台中/新北/新加坡/WA 的 PDF）。

【用法】conda safety-bot 環境（要有 ultralytics）：
    cd D:\\--main\\v8-dataset\\_v12_build
    python build_finetune_dataset_v12.py --dry     # 只印統計，不寫檔、不跑 YOLO、不產增強圖
    python build_finetune_dataset_v12.py           # 正式建置

做法：
  - train / val 讀 finetune_data_v11 目前的檔案，原封不動（val 不變，v11 與 v12 的 val 分數可直接比較）。
  - 新增 27 張全部進 train（source=ext3）：原圖 + 2 份增強（augment_v10，同 v10/v11），缺失列複製 2 份、合規 1 份。
  - YOLO 清單用 v8.Yolo 產生（沿用 yolo_cache）。
輸出：finetune_data_v12/{train,val}.jsonl、stats.json、split.csv、yolo_cache.json；增強圖在 uploads/augmented_v12/。
"""
import argparse, csv, json, random, re, sys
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

V11 = ROOT / "finetune_data_v11"
OUT = ROOT / "finetune_data_v12"
AUG_DIR = ROOT / "uploads" / "augmented_v12"
NEW_DIR = ROOT / "external_data" / "第1類_v2_images"
NEW_ANS = ROOT / "external_data" / "第1類_v2_答案.xlsx"
OVERSAMPLE = 2
SRC = "ext3"
SEED = 42


def nm(p): return str(p).replace("\\", "/").split("/")[-1]


def labels():
    ws = openpyxl.load_workbook(NEW_ANS, data_only=True)["工作表1"]
    per, cells = defaultdict(list), defaultdict(set)
    for r in ws.iter_rows(values_only=True):
        if r and r[0]:
            per[nm(r[0])].append({"item": str(r[3] or "").strip(), "result": str(r[4] or "").strip()})
            cells[nm(r[0])].add((int(r[2]), r[4] != "符合規定"))
    out = {}
    for n, rows in per.items():
        bad = [x for x in rows if x["result"] != "符合規定"]
        out[n] = ({"compliant": not bad, "findings": bad}, cells[n])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); args = ap.parse_args()
    train0 = v8.read_jsonl(V11 / "train.jsonl")
    val = v8.read_jsonl(V11 / "val.jsonl")
    lab = labels()
    assert len(lab) == 27, len(lab)
    missing = [n for n in lab if not (NEW_DIR / n).exists()]
    assert not missing, f"找不到新圖：{missing[:3]}"
    old_bases = {re.sub(r"__aug\d+", "", nm(e["image"]).rsplit(".", 1)[0]) for e in train0 + val}
    dup = [n for n in lab if n.rsplit(".", 1)[0] in old_bases]
    assert not dup, f"與 v11 重名：{dup[:3]}"

    cache = {}
    for p in (ROOT / "finetune_data_v10/yolo_cache.json", V11 / "yolo_cache.json", OUT / "yolo_cache.json"):
        if p.exists():
            cache.update(json.loads(p.read_text(encoding="utf-8")))
    yolo = None

    def block_for(path):
        nonlocal yolo
        key = v10.rel(path)
        if key not in cache:
            if args.dry:
                return "[dry-run 未跑 YOLO]"
            yolo = yolo or v8.Yolo()
            cache[key] = yolo.block(path)
        return cache[key]

    new_train = []
    for n, (resp, _) in sorted(lab.items()):
        src = NEW_DIR / n
        paths = [src]
        for k in range(v10.AUG_PER_IMAGE):
            dst = AUG_DIR / f"{src.stem}__aug{k}.jpg"
            if not args.dry:
                AUG_DIR.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    v10.augment_v10(src, dst, v10.seeded(f"{src.stem}#{k}"))
            paths.append(dst)
        reps = 1 if resp["compliant"] else OVERSAMPLE
        for p in paths:
            e = {"image": v10.rel(p), "prompt": f"{v8.PROMPT_PREFIX}\n\n{block_for(p)}",
                 "response": json.dumps(resp, ensure_ascii=False), "source": SRC}
            new_train += [e] * reps

    train = train0 + new_train
    random.Random(SEED).shuffle(train)

    def summ(rs):
        rr = [json.loads(e["response"]) for e in rs]
        return {"rows": len(rs), "unique_images": len({e["image"] for e in rs}),
                "compliant": sum(r["compliant"] for r in rr), "violation": sum(not r["compliant"] for r in rr),
                "by_source": dict(Counter(e.get("source") for e in rs)),
                "top_findings": Counter(f"{f['item']}｜{f['result']}" for r in rr for f in r["findings"]).most_common(20)}
    st = {"train": summ(train), "train_from_v11": summ(train0), "train_new_ext3": summ(new_train), "val": summ(val)}
    for k, v in st.items():
        print(f"{k:15s} rows={v['rows']:4d} 圖={v['unique_images']:4d} 合規={v['compliant']:4d} 缺失={v['violation']:4d} {v['by_source']}")
    cells = Counter(f"1.0{c[0]}{'違' if c[1] else '合'}" for _, cs in lab.values() for c in cs)
    print("新增原圖各格：", dict(sorted(cells.items())))
    if args.dry:
        print("(--dry：沒有寫任何檔案)"); return

    OUT.mkdir(exist_ok=True)
    for n, rs in (("train", train), ("val", val)):
        with open(OUT / f"{n}.jsonl", "w", encoding="utf-8") as f:
            for e in rs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    (OUT / "yolo_cache.json").write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    (OUT / "stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(V11 / "split.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    with open(OUT / "split.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerows(rows)
        for n, (_, cs) in sorted(lab.items()):
            b = n.rsplit(".", 1)[0]
            g = re.match(r"^(.*)_p(\d+)_", b)
            w.writerow([b, "train", SRC, f"{SRC}:{g.group(1)}_p{g.group(2)}" if g else f"{SRC}:{b}",
                        ";".join(f"1.0{c[0]}{'違' if c[1] else '合'}" for c in sorted(cs))])
    miss = [e["image"] for e in train + val if not (ROOT / e["image"]).exists()]
    print("圖片檢查：", f"有 {len(miss)} 列引用的圖檔不存在" if miss else "全部都在")
    print("完成。輸出在", OUT)


if __name__ == "__main__":
    main()
