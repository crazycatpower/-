# -*- coding: utf-8 -*-
"""
v13 = v12（train/val 不動）+ 預標審核第一批中「你的決定＝同意／修改」的圖（來源：Roboflow rf_mobscaf、rf_ladder，CC BY 4.0）。

【用法】conda safety-bot 環境（要有 ultralytics）：
    cd D:\\--main\\v8-dataset\\_v13_build
    python build_finetune_dataset_v13.py --dry     # 只印統計，不寫檔、不跑 YOLO、不產增強圖
    python build_finetune_dataset_v13.py           # 正式建置

做法：
  - val 讀 finetune_data_v12，原封不動（可直接與 v11、v12 比較）。
  - train 讀 finetune_data_v12 後去掉「違規列複製」的重複列（每張圖每個版本只留 1 列），
    並替舊圖補增強到每張原圖共 --aug 份（舊圖原本 2 份，補的放 uploads/augmented_v13/）。
  - 審核表 _rf_prelabel/預標審核_batch1.xlsx：「你的決定」＝同意 → 用預標；＝修改 → 用「改成」欄；空白或不收 → 不收。
  - 原圖（不畫框）複製到 external_data/rf_batch1_images/，檔名＝<資料集>_<原檔名>.jpg。
  - 新圖全部進 train（source=rf1、rf2、pdf3）：原圖 + --aug 份增強（augment_v10），預設不複製（--oversample 1）。
  - 預設 --aug 4、--oversample 1；要回到 v12 的做法用 --aug 2 --oversample 2。
輸出：finetune_data_v13/{train,val}.jsonl、stats.json、split.csv、yolo_cache.json、added_rf.csv；增強圖在 uploads/augmented_v13/。
"""
import argparse, csv, json, random, re, shutil, sys
from collections import Counter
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

V12 = ROOT / "finetune_data_v12"
OUT = ROOT / "finetune_data_v13"
AUG_DIR = ROOT / "uploads" / "augmented_v13"
NEW_DIR = ROOT / "external_data" / "rf_batch1_images"
REVIEWS = [("rf1", ROOT / "_rf_prelabel" / "預標審核_batch1.xlsx"),
           ("rf2", ROOT / "_rf_prelabel" / "預標審核_batch2.xlsx"),
           ("pdf3", ROOT / "_rf_prelabel" / "預標審核_batch3.xlsx")]  # 新的一批就加一行
OVERSAMPLE = 1   # 預設不複製違規列
AUG_TOTAL = 4    # 每張原圖的增強份數（v12 為 2）
SEED = 42

ITEMS = {  # 項次編號 → v12 資料裡的 item 原文
    "1.01": "於高差2公尺以上之工作場所邊緣及開口部分，",
    "1.02": "於高差2公尺以上之處所進行作業時",
    "1.03": "於石綿板、鐵皮板、瓦、木板、茅草、塑膠等易踏穿材料構築之屋頂從事作業時",
    "1.04": "於高差超過1.5公尺以上之場所作業",
    "1.05": "高差超過2層樓或7.5公尺以上之鋼構建築，",
    "1.06": "使用移動式起重機吊掛平台從事貨物、機械等之吊升",
    "1.07": "於2公尺以上",
    "1.08": "護欄高度未符合安全規定(具有高度90公分以上之上欄杆、高度在35公分以上，55公分以下之中間欄杆、腳趾板)",
}


def nm(p): return str(p).replace("\\", "/").split("/")[-1]


def parse_fix(text):
    """「改成」欄：『合規』或『1.0x <item><result>』，多項用換行或分號隔開。"""
    text = (text or "").strip()
    if text.startswith("合規"):
        return {"compliant": True, "findings": []}
    finds = []
    for part in re.split(r"[;；\n]+", text):
        part = part.strip()
        m = re.match(r"^(1\.0\d)\s*(.*)$", part)
        if not m:
            raise ValueError(f"看不懂的改成內容：{part!r}")
        code, rest = m.group(1), m.group(2).strip()
        item = ITEMS[code]
        head = item.rstrip("，")
        res = rest[len(head):].lstrip("，, □") if rest.startswith(head) else rest
        if not res:
            raise ValueError(f"缺少缺失描述：{part!r}")
        finds.append({"item": item, "result": res})
    return {"compliant": False, "findings": finds}


def labels():
    out = {}
    for src_tag, path in REVIEWS:
        if not path.exists():
            print(f"（略過：找不到 {path.name}）"); continue
        ws = openpyxl.load_workbook(path, data_only=True)["審核清單"]
        h = [c.value for c in ws[1]]
        for r in ws.iter_rows(min_row=2, values_only=True):
            d = dict(zip(h, r))
            dec = (d["你的決定"] or "").strip()
            if dec == "同意":
                if d["合規"] == "合規":
                    resp = {"compliant": True, "findings": []}
                elif d["項次編號"]:
                    resp = {"compliant": False, "findings": [{"item": d["檢查項目（item 全文）"], "result": d["缺失描述（result 全文）"]}]}
                else:
                    raise ValueError(f"{path.name} 第 {d['編號']} 張選同意，但沒有預標答案")
            elif dec == "修改":
                resp = parse_fix(d["改成（項次與缺失全文）"])
            else:
                continue
            src = (ROOT / d["圖檔路徑"]).resolve()
            name = f"{d['來源資料集']}_{src.name.split('.rf.')[0]}"
            name = name if name.lower().endswith(".jpg") else name.rsplit(".", 1)[0] + ".jpg"
            assert name not in out, f"重複收錄：{name}"
            d["_batch"] = path.name
            out[name] = (resp, src, d, src_tag)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--aug", type=int, default=AUG_TOTAL, help="每張原圖的增強份數")
    ap.add_argument("--oversample", type=int, default=OVERSAMPLE, help="違規列複製份數（1＝不複製）")
    args = ap.parse_args()
    raw0 = v8.read_jsonl(V12 / "train.jsonl")
    seen, train0 = set(), []
    for e in raw0:   # 去掉 v12 的違規列複製
        k = json.dumps(e, ensure_ascii=False, sort_keys=True)
        if k not in seen:
            seen.add(k); train0.append(e)
    if args.oversample > 1:
        train0 = [x for e in train0 for x in ([e] * (1 if json.loads(e["response"])["compliant"] else args.oversample))]
    val = v8.read_jsonl(V12 / "val.jsonl")
    lab = labels()
    miss = [n for n, (_, s, _, _) in lab.items() if not s.exists()]
    assert not miss, f"找不到原圖：{miss[:3]}"
    old_bases = {re.sub(r"__aug\d+", "", nm(e["image"]).rsplit(".", 1)[0]) for e in train0 + val}
    dup = [n for n in lab if n.rsplit(".", 1)[0] in old_bases]
    assert not dup, f"與 v12 重名：{dup[:3]}"
    for n, (resp, _, _, _) in lab.items():
        for f in resp["findings"]:
            assert f["item"] in ITEMS.values(), f"{n} 的 item 不在標準清單：{f['item']}"

    cache = {}
    for p in (ROOT / "finetune_data_v10/yolo_cache.json", ROOT / "finetune_data_v11/yolo_cache.json",
              V12 / "yolo_cache.json", OUT / "yolo_cache.json"):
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

    # 舊圖補增強：每張原圖補到 args.aug 份
    groups = {}
    for e in train0:
        b = re.sub(r"__aug\d+", "", nm(e["image"]).rsplit(".", 1)[0])
        groups.setdefault(b, []).append(e)
    extra_old = []
    for b, es in sorted(groups.items()):
        orig = [e for e in es if "__aug" not in nm(e["image"])]
        if not orig:
            continue
        o = orig[0]; src = ROOT / o["image"]
        have = {int(m.group(1)) for e in es for m in [re.search(r"__aug(\d+)", nm(e["image"]))] if m}
        augsrc = next((e.get("source") for e in es if "__aug" in nm(e["image"])), o.get("source"))
        reps = 1 if json.loads(o["response"])["compliant"] else args.oversample
        for k in range(args.aug):
            if k in have:
                continue
            dst = AUG_DIR / f"{src.stem}__aug{k}.jpg"
            if not args.dry:
                AUG_DIR.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    v10.augment_v10(src, dst, v10.seeded(f"{src.stem}#{k}"))
            e = {"image": v10.rel(dst), "prompt": f"{v8.PROMPT_PREFIX}\n\n{block_for(dst)}",
                 "response": o["response"], "source": augsrc}
            extra_old += [e] * reps

    new_train = []
    for n, (resp, src0, _, SRC) in sorted(lab.items()):
        src = NEW_DIR / n
        if not args.dry:
            NEW_DIR.mkdir(parents=True, exist_ok=True)
            if not src.exists():
                shutil.copy2(src0, src)
        paths = [src]
        for k in range(args.aug):
            dst = AUG_DIR / f"{src.stem}__aug{k}.jpg"
            if not args.dry:
                AUG_DIR.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    v10.augment_v10(src, dst, v10.seeded(f"{src.stem}#{k}"))
            paths.append(dst)
        reps = 1 if resp["compliant"] else args.oversample
        for p in paths:
            e = {"image": v10.rel(p), "prompt": f"{v8.PROMPT_PREFIX}\n\n{block_for(p)}",
                 "response": json.dumps(resp, ensure_ascii=False), "source": SRC}
            new_train += [e] * reps

    train = train0 + extra_old + new_train
    random.Random(SEED).shuffle(train)

    def summ(rs):
        rr = [json.loads(e["response"]) for e in rs]
        return {"rows": len(rs), "unique_images": len({e["image"] for e in rs}),
                "compliant": sum(r["compliant"] for r in rr), "violation": sum(not r["compliant"] for r in rr),
                "by_source": dict(Counter(e.get("source") for e in rs)),
                "top_findings": Counter(f"{f['item']}｜{f['result']}" for r in rr for f in r["findings"]).most_common(20)}
    st = {"train": summ(train), "train_from_v12": summ(train0), "train_old_extra_aug": summ(extra_old) if extra_old else {"rows": 0, "unique_images": 0, "compliant": 0, "violation": 0, "by_source": {}}, "train_new_rf": summ(new_train), "val": summ(val)}
    for k, v in st.items():
        print(f"{k:15s} rows={v['rows']:4d} 圖={v['unique_images']:4d} 合規={v['compliant']:4d} 缺失={v['violation']:4d} {v['by_source']}")
    code = {v: k for k, v in ITEMS.items()}
    cells = Counter((code[f["item"]] if f["item"] in code else "?") for r, _, _, _ in lab.values() for f in r["findings"])
    cells["合規"] = sum(r["compliant"] for r, _, _, _ in lab.values())
    print(f"新增原圖 {len(lab)} 張，各項次：", dict(sorted(cells.items())))
    if args.dry:
        print("(--dry：沒有寫任何檔案)"); return

    OUT.mkdir(exist_ok=True)
    for n, rs in (("train", train), ("val", val)):
        with open(OUT / f"{n}.jsonl", "w", encoding="utf-8") as f:
            for e in rs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    (OUT / "yolo_cache.json").write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    (OUT / "stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(V12 / "split.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    with open(OUT / "split.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerows(rows)
        for n, (resp, _, _, SRC) in sorted(lab.items()):
            tag = ";".join(sorted({code[x["item"]] + "違" for x in resp["findings"]})) or "合"
            w.writerow([n.rsplit(".", 1)[0], "train", SRC, f"{SRC}:{n.rsplit('.', 1)[0]}", tag])
    with open(OUT / "added_rf.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["新檔名", "source", "審核表", "審核表編號", "原圖路徑", "決定", "compliant", "findings"])
        for n, (resp, src0, d, SRC) in sorted(lab.items()):
            w.writerow([n, SRC, d["_batch"], d["編號"], d["圖檔路徑"], d["你的決定"], resp["compliant"],
                        json.dumps(resp["findings"], ensure_ascii=False)])
    miss = [e["image"] for e in train + val if not (ROOT / e["image"]).exists()]
    print("圖片檢查：", f"有 {len(miss)} 列引用的圖檔不存在" if miss else "全部都在")
    print("完成。輸出在", OUT)


if __name__ == "__main__":
    main()
