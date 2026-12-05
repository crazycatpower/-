# -*- coding: utf-8 -*-
"""
v11：只做「墜落防止 1.01~1.08」。資料 = v10 中與墜落防止有關的圖 + 新增的「第1類_v1」28 張。

【用法】conda safety-bot 環境（要有 ultralytics）：
    cd D:\\--main\\v8-dataset\\_v11_build
    python build_finetune_dataset_v11.py --dry     # 只印統計，不寫檔、不跑 YOLO
    python build_finetune_dataset_v11.py           # 正式建置

做法：
  1. v10 的 train/val/test_external 逐列檢查，「這張圖有墜落防止(1.01~1.08)的答案」才保留：
       real/aug/val：答案.xlsx 的大類 1、子項 1~8；ext/ext_test：外部來源_答案.xlsx 同樣條件；
       web：標註的 findings 含 1.01~1.08 文字（web 的合規圖沒有分類資訊，不收）。
     保留下來的列，response 只留 1.01~1.08 的 findings，compliant 依此重算；
     原圖與增強圖都沿用 v10 的（v10 已含增強，不重做），YOLO 清單沿用 v10 的 prompt。
     缺失列依 v10 規則複製 2 份（先依 image+response 去重，再依新標籤重新過採樣）。
  2. 新增 28 張（第1類_v1_答案.xlsx）：原圖 + 2 份增強（augment_v10，同 v10），缺失複製 2 份，
     source=ext2，全部進 train。
  3. val：v10 val 篩出的列；test_external：v10 test_external 篩出的列（兩者的圖與 v10 相同，便於比較）。
輸出：finetune_data_v11/{train,val,test_external}.jsonl、stats.json、yolo_cache.json；
      增強圖在 uploads/augmented_v11/。
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "_v10_build"))
import build_finetune_dataset_v8 as v8          # noqa: E402
import build_finetune_dataset_v10 as v10        # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

V10_DIR = ROOT / "finetune_data_v10"
OUT_DIR = ROOT / "finetune_data_v11"
AUG_DIR = ROOT / "uploads" / "augmented_v11"
NEW_IMG_DIR = ROOT / "external_data" / "第1類_v1_images"
NEW_ANSWERS = ROOT / "external_data" / "第1類_v1_答案.xlsx"
REAL_ANSWERS = ROOT / "答案.xlsx"
EXT_ANSWERS = ROOT / "external_data" / "外部來源_答案.xlsx"
YOLO_CACHE = OUT_DIR / "yolo_cache.json"
OVERSAMPLE = 2
NEW_SOURCE = "ext2"

CHECKLIST = (ROOT / "audit_checklist.py").read_text(encoding="utf-8")
FALL_TEXTS = [t for _, t in re.findall(r'ChecklistItem\("(1\.0[1-8])", "[^"]*", "([^"]+)"\)', CHECKLIST)]
assert len(FALL_TEXTS) == 8


def is_fall_item(item: str) -> bool:
    return any(item.strip()[:12] == t[:12] for t in FALL_TEXTS)


def name_of(p) -> str:
    return str(p).replace("\\", "/").split("/")[-1]


def base_of(image_path: str) -> str:
    return re.sub(r"__aug\d+", "", name_of(image_path).rsplit(".", 1)[0]) + ".jpg"


def fall_names(path: Path, sheet=None) -> set:
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb[sheet] if sheet else wb.active
    return {name_of(r[0]) for r in ws.iter_rows(values_only=True)
            if r and r[0] and r[1] == 1 and isinstance(r[2], int) and 1 <= r[2] <= 8}


def new_labels() -> dict:
    ws = openpyxl.load_workbook(NEW_ANSWERS, data_only=True)["工作表1"]
    per = defaultdict(list)
    for r in ws.iter_rows(values_only=True):
        if r and r[0]:
            per[name_of(r[0])].append({"item": str(r[3] or "").strip(), "result": str(r[4] or "").strip()})
    out = {}
    for n, rows in per.items():
        bad = [x for x in rows if x["result"] != "符合規定"]
        out[n] = {"compliant": not bad, "findings": bad}
    return out


def filter_rows(rows, source_kind, real_ok, ext_ok):
    """回傳 (去重後的保留列 [(row, new_resp)])。"""
    seen, out = set(), []
    for e in rows:
        r = json.loads(e["response"])
        fall = [x for x in r["findings"] if is_fall_item(x["item"])]
        src = e.get("source")
        b = base_of(e["image"])
        if source_kind == "val":
            ok = b in real_ok
        elif source_kind == "test":
            ok = b in ext_ok
        elif src in ("real", "aug"):
            ok = b in real_ok
        elif src == "ext":
            ok = b in ext_ok
        elif src == "web":
            ok = bool(fall)
        else:
            ok = False
        if not ok:
            continue
        for x in fall:   # 1.08 缺失文字統一成規範表的寫法（v10 的部分列是「未符合標準」）
            if x["item"].startswith("護欄高度未符合安全規定") and x["result"] == "未符合標準":
                x["result"] = "護欄高度未符合安全規定"
        resp = {"compliant": not fall, "findings": fall}
        key = (e["image"], json.dumps(resp, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        out.append((e, resp))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    real_ok = fall_names(REAL_ANSWERS)
    ext_ok = fall_names(EXT_ANSWERS, "工作表1")
    tr = v8.read_jsonl(V10_DIR / "train.jsonl")
    va = v8.read_jsonl(V10_DIR / "val.jsonl")
    te = v8.read_jsonl(V10_DIR / "test_external.jsonl")

    def expand(pairs):
        rows = []
        for e, resp in pairs:
            reps = 1 if resp["compliant"] else OVERSAMPLE
            rows += [dict(e, response=json.dumps(resp, ensure_ascii=False))] * reps
        return rows

    old_train = expand(filter_rows(tr, "train", real_ok, ext_ok))
    val = [dict(e, response=json.dumps(r, ensure_ascii=False)) for e, r in filter_rows(va, "val", real_ok, ext_ok)]
    test = [dict(e, response=json.dumps(r, ensure_ascii=False)) for e, r in filter_rows(te, "test", real_ok, ext_ok)]

    labels = new_labels()
    assert len(labels) == 28, len(labels)
    missing = [n for n in labels if not (NEW_IMG_DIR / n).exists()]
    assert not missing, f"找不到新圖：{missing[:3]}"

    cache = {}
    for p in (V10_DIR / "yolo_cache.json", YOLO_CACHE):
        if p.exists():
            cache.update(json.loads(p.read_text(encoding="utf-8")))
    yolo = None

    def block_for(path: Path):
        nonlocal yolo
        key = v10.rel(path)
        if key not in cache:
            if args.dry:
                return "[dry-run 未跑 YOLO]"
            if yolo is None:
                yolo = v8.Yolo()
            cache[key] = yolo.block(path)
        return cache[key]

    def example(path: Path, resp: dict, source: str):
        return {"image": v10.rel(path), "prompt": f"{v8.PROMPT_PREFIX}\n\n{block_for(path)}",
                "response": json.dumps(resp, ensure_ascii=False), "source": source}

    new_train = []
    for n, resp in sorted(labels.items()):
        src = NEW_IMG_DIR / n
        reps = 1 if resp["compliant"] else OVERSAMPLE
        paths = [src]
        for k in range(v10.AUG_PER_IMAGE):
            dst = AUG_DIR / f"{src.stem}__aug{k}.jpg"
            if not args.dry:
                AUG_DIR.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    v10.augment_v10(src, dst, v10.seeded(f"{src.stem}#{k}"))
            paths.append(dst)
        for p in paths:
            if args.dry and not p.exists():
                new_train += [{"image": v10.rel(p) if p.is_absolute() else str(p), "prompt": "", "source": NEW_SOURCE,
                               "response": json.dumps(resp, ensure_ascii=False)}] * reps
            else:
                new_train += [example(p, resp, NEW_SOURCE)] * reps

    train = old_train + new_train
    random.Random(42).shuffle(train)

    def summarize(rows):
        resp = [json.loads(e["response"]) for e in rows]
        return {"rows": len(rows), "unique_images": len({e["image"] for e in rows}),
                "compliant": sum(r["compliant"] for r in resp), "violation": sum(not r["compliant"] for r in resp),
                "by_source": dict(Counter(e.get("source") for e in rows)),
                "top_findings": Counter(f"{f['item']}｜{f['result']}" for r in resp for f in r["findings"]).most_common(20)}

    stats = {"train_total": summarize(train), "train_from_v10": summarize(old_train),
             "train_new_ext2": summarize(new_train), "val": summarize(val), "test_external": summarize(test)}
    for k, v in stats.items():
        print(f"{k:16s} rows={v['rows']:5d} 圖={v['unique_images']:4d} 合規={v['compliant']:4d} 缺失={v['violation']:4d} {v['by_source']}")
    if args.dry:
        print("\n(--dry：沒有寫任何檔案)")
        return
    OUT_DIR.mkdir(exist_ok=True)
    YOLO_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    for name, rows in (("train", train), ("val", val), ("test_external", test)):
        with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    miss = [e["image"] for e in train + val + test if not (ROOT / e["image"]).exists()]
    print("\n圖片檢查：", f"有 {len(miss)} 列引用的圖檔不存在" if miss else "全部都在")
    print("完成。輸出在", OUT_DIR)


if __name__ == "__main__":
    main()
