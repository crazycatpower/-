# -*- coding: utf-8 -*-
"""
v13 評測（Gemma 4 + LoRA）：在 finetune_data_v13/val.jsonl（28 張原圖）上評分，可一次比較多個 adapter / checkpoint。

兩個入口，只差「YOLO 清單從哪來」：
  python test_v13_val.py       直接用 val.jsonl 裡存好的 YOLO 清單（就是訓練時用 best.pt / conf=0.25 算的，不受環境影響）
  python test_v13_val_live.py  實際跑 YOLO（benchmark.run_yolo，需要 ultralytics 與 best.pt），測「整條推論流程」

用法（v8-dataset 資料夾、gemma4 環境）：
  python test_v13_val.py gemma4-e2b-audit-lora-v13/final
  python test_v13_val.py gemma4-e2b-audit-lora-v13/checkpoint-40 gemma4-e2b-audit-lora-v13/checkpoint-80 ...
  （PowerShell 不會展開萬用字元，請逐一列出）
選項：
  --load-4bit   底座用 4-bit 載入（和訓練一致，也比較省顯存；預設 bf16，約 10GB，12GB 顯卡可能很緊）
  --val PATH    指定別的 jsonl（預設 finetune_data_v13/val.jsonl）

輸出：eval_results/<資料夾>_<checkpoint>[_live].json（逐張結果）＋ 最後印出各 adapter 的比較表。
判分沿用 eval_metrics.py（二分類：有 findings = 違規；項次：micro precision/recall/F1 與整張完全一致率）。
注意：val 只有 28 張（違規 17、合規 11），一張的差別就是 3~4 個百分點，分數只能當參考。
推論一定要保持 use_cache=True（Gemma 4 的 KV 共用層靠 cache，關掉會算錯）。
"""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel

from eval_metrics import gt_of, item_confusion, metrics, per_item_recall, pred_items, result_scores, status_of
from finetune_gemma4_v13 import MODEL_ID as HF_MODEL_ID, SYSTEM_PROMPT   # 與訓練逐字一致

BASE_DIR = Path(__file__).resolve().parent
VAL = BASE_DIR / "finetune_data_v13" / "val.jsonl"
OUT_DIR = BASE_DIR / "eval_results"
PREFIX = "請分析這張施工現場照片的職安合規性。\n\n"
MAX_SIDE = 896   # 與訓練相同的縮圖上限


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else BASE_DIR / p


def _local_model_dir():
    snap = Path.home() / ".cache" / "huggingface" / "hub" / "models--google--gemma-4-E2B-it" / "snapshots"
    return next(snap.glob("*"), None) if snap.exists() else None


def predict_violation(text):
    t = text.strip()
    s, e = t.find("{"), t.rfind("}")
    if s == -1 or e == -1:
        return None, None
    try:
        data = json.loads(t[s:e + 1])
    except Exception:
        return None, None
    return bool(data.get("findings", [])), data


def _load_image(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    if max(w, h) > MAX_SIDE:
        s = MAX_SIDE / max(w, h)
        img = img.resize((int(w * s), int(h * s)))
    return img


def main(live_yolo=False):
    ap = argparse.ArgumentParser()
    ap.add_argument("adapters", nargs="+")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--val", default=str(VAL))
    args = ap.parse_args()

    paths = [BASE_DIR / a for a in args.adapters]
    for p in paths:
        if not (p / "adapter_config.json").exists():
            raise SystemExit(f"找不到 adapter：{p}（需有 adapter_config.json）")
    rows = [json.loads(l) for l in open(args.val, encoding="utf-8") if l.strip()]
    miss = [r["image"] for r in rows if not _abs(r["image"]).exists()]
    if miss:
        raise SystemExit(f"缺圖 {len(miss)} 張，例如 {miss[:3]}")
    print(f"評測集：{args.val}，{len(rows)} 張；YOLO 清單：{'即時跑' if live_yolo else '用 jsonl 裡存好的'}")

    run_yolo = None
    if live_yolo:
        import benchmark
        bp = Path(benchmark.__file__).resolve().parent / "best.pt"
        if not bp.exists() or bp.stat().st_size < 1_000_000:
            raise SystemExit("即時跑 YOLO 需要真正的 best.pt 放在 benchmark.py 同資料夾（可從 _v10_build\\best.pt 複製）；"
                             "gemma4 環境也要 pip install ultralytics。")
        run_yolo = benchmark.run_yolo
    yolo_cache = {}

    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "無 GPU")
    local = _local_model_dir()
    load_id = str(local) if local else HF_MODEL_ID
    kw = {"local_files_only": True} if local else {}
    processor = AutoProcessor.from_pretrained(load_id, **kw)
    qkw = {}
    if args.load_4bit:
        qkw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["vision_tower", "audio_tower", "embed_vision", "embed_audio", "lm_head"])
    base = AutoModelForImageTextToText.from_pretrained(load_id, device_map={"": 0}, dtype=torch.bfloat16, **qkw, **kw)
    names = [f"a{i}" for i in range(len(paths))]     # adapter 名稱不能含 "."
    model, prev = None, None                          # 一次只留一個 adapter 在 GPU

    OUT_DIR.mkdir(exist_ok=True)
    summaries = {}
    for arg, n, p in zip(args.adapters, names, paths):
        if model is None:
            model = PeftModel.from_pretrained(base, str(p), adapter_name=n)
        else:
            model.load_adapter(str(p), adapter_name=n)
            model.set_adapter(n)
            model.delete_adapter(prev)
            torch.cuda.empty_cache()
        model.eval()
        prev = n
        print(f"\n===== {arg} =====", flush=True)
        res = []
        for i, ex in enumerate(rows, 1):
            t0 = time.perf_counter()
            img_path = _abs(ex["image"])
            if run_yolo:
                if img_path not in yolo_cache:
                    yolo_cache[img_path] = run_yolo(img_path)[1]
                prompt = PREFIX + yolo_cache[img_path]
            else:
                prompt = ex["prompt"]
            img = _load_image(img_path)
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]},
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=text, images=[[img]], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=512, do_sample=False, use_cache=True)
            out_text = processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            pred, data = predict_violation(out_text)
            gt, gitems = gt_of(ex["response"])
            status = status_of(pred, gt)
            res.append({"image": Path(ex["image"]).name, "source": ex.get("source"), "gt_violation": gt,
                        "pred_violation": pred, "status": status, "gt_items": sorted(gitems),
                        "pred_items": sorted(pred_items(data)), "gt_response": ex["response"], "output": out_text[:800]})
            print(f"[{i}/{len(rows)}] {Path(ex['image']).name} gt={gt} pred={pred} {status} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)
        summary = {"val": metrics(res)}
        conf = item_confusion(res)
        rscore = result_scores(res)
        summaries[arg] = summary
        out = OUT_DIR / (p.parent.name + "_" + p.name + ("_live" if live_yolo else "") + ".json")
        out.write_text(json.dumps({"adapter": arg, "yolo": "live" if live_yolo else "stored", "summary": summary,
                                   "per_item_recall(hit,total)": per_item_recall(res), "item_confusion": conf, "result_scores": rscore, "rows": res},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        conf = item_confusion(res)
        rscore = result_scores(res)
        print("項次混淆（列=標準答案，欄=預測；'無'=沒預測任何項次）：")
        for g_, c_ in conf.items():
            print(f"  {g_}: {c_}")
        print("result 一字不差（僅項次命中者）：", rscore, flush=True)

    keys = ["accuracy", "accuracy_strict", "recall", "precision", "f1", "item_f1", "exact_match", "errors"]
    print("\n--- val ---")
    print("adapter".ljust(52) + "".join(k[:12].rjust(14) for k in keys))
    for arg, s in summaries.items():
        print(arg.ljust(52) + "".join(str(s["val"][k]).rjust(14) for k in keys))


if __name__ == "__main__":
    main(live_yolo=False)
