# -*- coding: utf-8 -*-
"""把評測結果裡「項次已命中」的 (標準 result, 預測 result) 配對匯出，供 LLM 裁判（Claude）逐張看圖判斷語意是否相符。
用法： python export_result_pairs.py eval_results/<xxx>.json [--val finetune_data_v12/val.jsonl]
輸出： eval_results/result_pairs_<xxx>.json   （把這個檔交給裁判；裁判回傳的判決存成 result_judged_<xxx>.json）

評分準則（裁判統一使用）：
  相符      ：兩句描述的是同一種缺失（寫法不同也算）。
  不同但成立：兩句描述不同的缺失，但看圖後預測的缺失在這張圖也確實存在（標準答案只記了其中一個）。
  不符      ：預測的缺失在圖中看不出來，或與標準答案矛盾。
裁判看得到圖，但不知道哪個是模型輸出前先看圖與 項次條文，再看兩句（順序隨機，標 A/B）。
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_metrics as m

BASE = Path(__file__).resolve().parent


def main():
    src = Path(sys.argv[1])
    val = BASE / (sys.argv[sys.argv.index("--val") + 1] if "--val" in sys.argv else "finetune_data_v12/val.jsonl")
    paths = {Path(json.loads(l)["image"]).name: json.loads(l)["image"] for l in open(val, encoding="utf-8") if l.strip()}
    d = json.load(open(src, encoding="utf-8"))
    rnd = random.Random(0)
    out = []
    for r in d["rows"]:
        try:
            gt = {m.norm_item(f["item"]): f["result"] for f in json.loads(r["gt_response"])["findings"]}
            o = r["output"]
            pred = {m.canon_item(m.norm_item(f["item"])): f["result"]
                    for f in json.loads(o[o.find("{"):o.rfind("}") + 1])["findings"]}
        except Exception:
            continue
        for it, res in gt.items():
            if it in pred:
                flip = rnd.random() < 0.5
                out.append({"image": r["image"], "image_path": paths.get(r["image"]), "item_code": m.code_of(it), "item": it,
                            "A": pred[it] if flip else res, "B": res if flip else pred[it],
                            "_A_is": "pred" if flip else "gold", "verdict": None})
    dst = src.parent / ("result_pairs_" + src.stem + ".json")
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(out)} 組配對 → {dst}")


if __name__ == "__main__":
    main()
