# -*- coding: utf-8 -*-
"""
診斷：模型「合規判斷」與「項次選擇」到底卡在哪（teacher forcing，不生成）。

對每筆資料，用標準答案餵進去，量每個 token 的交叉熵，分成幾組：
  compliant  ：true/false 那個 token
  item_decide：項次句子「第一個能和其他項次區分的字」所在的 token（例如 1.01 vs 1.02 的「工」vs「處」）
  item_rest  ：項次句子其餘 token
  result     ：result（缺失描述）句子的 token
  struct     ：其他（JSON 結構等）
並報告 item_decide 位置上「模型 argmax 是否等於標準答案」、以及錯的時候選了哪個項次。

怎麼讀結果：
  train 的 item_decide loss 已接近 0、val 很高、argmax 準確率差很多 → 泛化問題（資料／圖像分不出來），調 loss 權重幫助有限。
  train 的 item_decide loss 也還高、argmax 在 train 上也常錯           → 欠擬合，加權重 / 多訓練才有用。

用法（v8-dataset 資料夾、gemma4 環境）：
  python diagnose_item_loss.py                                  # 預設診斷 v11 final，用 finetune_data_v11
  python diagnose_item_loss.py --adapter gemma4-e2b-audit-lora-v12/final --data-dir finetune_data_v12
  python diagnose_item_loss.py --train-n 200 --load-4bit
train 只抽「原圖」（不含 __aug），每個項次最多 --train-n / 項次數 筆；val 全部。
輸出：eval_results/diagnose_<adapter資料夾>_<checkpoint>.json
"""
import argparse
import collections
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel

from finetune_gemma4_v11 import MODEL_ID as HF_MODEL_ID, SYSTEM_PROMPT   # 與訓練逐字一致（v11/v12 相同）

BASE_DIR = Path(__file__).resolve().parent
MAX_SIDE = 896
CODE = [("於高差2公尺以上之工作場所", "1.01"), ("於高差2公尺以上之處所", "1.02"), ("於石綿板", "1.03"),
        ("於高差超過1.5公尺", "1.04"), ("高差超過2層樓", "1.05"), ("使用移動式起重機", "1.06"),
        ("護欄高度", "1.08"), ("於2公尺以上", "2m+")]


def code_of(item):
    for pre, c in CODE:
        if item.startswith(pre):
            return c
    return item[:8]


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else BASE_DIR / p


def _load_image(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    if max(w, h) > MAX_SIDE:
        s = MAX_SIDE / max(w, h)
        img = img.resize((int(w * s), int(h * s)))
    return img


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def find_sub(ids, pat):
    for i in range(len(ids) - len(pat), -1, -1):
        if ids[i:i + len(pat)] == pat:
            return i
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="gemma4-e2b-audit-lora-v11/final")
    ap.add_argument("--data-dir", default="finetune_data_v11")
    ap.add_argument("--train-n", type=int, default=120)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--no-cache", action="store_true", help="前向時用 use_cache=False（和訓練時的路徑一致）")
    args = ap.parse_args()

    data = BASE_DIR / args.data_dir
    train = [json.loads(l) for l in open(data / "train.jsonl", encoding="utf-8") if l.strip()]
    val = [json.loads(l) for l in open(data / "val.jsonl", encoding="utf-8") if l.strip()]

    cands = sorted({f["item"] for r in train + val for f in json.loads(r["response"])["findings"]})
    print("項次候選（%d 種）：" % len(cands))
    for c in cands:
        print("  ", code_of(c), c[:40])

    # train：只取原圖、單一 finding 或合規；每個 code 抽樣
    rnd = random.Random(0)
    by = collections.defaultdict(list)
    for r in train:
        if "__aug" in r["image"]:
            continue
        fs = json.loads(r["response"])["findings"]
        if len(fs) > 1:
            continue
        by[code_of(fs[0]["item"]) if fs else "合規"].append(r)
    per = max(1, args.train_n // max(1, len(by)))
    train_s = []
    for k, v in by.items():
        rnd.shuffle(v)
        train_s += v[:per]
    print("train 抽樣：", {k: min(len(v), per) for k, v in by.items()}, "共", len(train_s))
    sets = {"train": train_s, "val": [r for r in val if len(json.loads(r["response"])["findings"]) <= 1]}

    snap = Path.home() / ".cache" / "huggingface" / "hub" / "models--google--gemma-4-E2B-it" / "snapshots"
    local = next(snap.glob("*"), None) if snap.exists() else None
    load_id = str(local) if local else HF_MODEL_ID
    kw = {"local_files_only": True} if local else {}
    processor = AutoProcessor.from_pretrained(load_id, **kw)
    tok = processor.tokenizer
    qkw = {}
    if args.load_4bit:
        qkw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["vision_tower", "audio_tower", "embed_vision", "embed_audio", "lm_head"])
    base = AutoModelForImageTextToText.from_pretrained(load_id, device_map={"": 0}, dtype=torch.bfloat16, **qkw, **kw)
    model = PeftModel.from_pretrained(base, str(BASE_DIR / args.adapter))
    model.eval()
    TMPL = tok.encode("<|turn>model\n", add_special_tokens=False)

    out_rows = []
    skipped = collections.Counter()
    for split, rows in sets.items():
        for i, ex in enumerate(rows, 1):
            resp = ex["response"]
            j = json.loads(resp)
            gold_item = j["findings"][0]["item"] if j["findings"] else None
            gold_res = j["findings"][0]["result"] if j["findings"] else None
            img = _load_image(_abs(ex["image"]))
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ex["prompt"]}]},
                {"role": "assistant", "content": [{"type": "text", "text": resp}]},
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False).strip()
            batch = processor(text=text, images=[[img]], return_tensors="pt").to(model.device)
            ids = batch["input_ids"][0].tolist()
            cut = find_sub(ids, TMPL)
            if cut < 0:
                skipped["no_template"] += 1
                continue
            a0 = cut + len(TMPL)
            enc = tok(resp, add_special_tokens=False, return_offsets_mapping=True)
            r_ids, offs = enc["input_ids"], enc["offset_mapping"]
            if ids[a0:a0 + len(r_ids)] != r_ids:
                skipped["tokenize_mismatch"] += 1
                continue
            with torch.no_grad():
                logits = model(**batch, use_cache=not args.no_cache).logits[0]
            sl = logits[a0 - 1:a0 - 1 + len(r_ids)].float()      # 預測答案每個 token 的 logits
            tgt = torch.tensor(r_ids, device=sl.device)
            loss = F.cross_entropy(sl, tgt, reduction="none").cpu().tolist()
            top1 = sl.argmax(-1).cpu().tolist()

            def tok_at(ch):
                for k, (s, e) in enumerate(offs):
                    if s <= ch < e:
                        return k
                return None

            groups = collections.defaultdict(list)
            role = ["struct"] * len(r_ids)
            ci = resp.find('"compliant":')
            ck = tok_at(resp.find("true" if j["compliant"] else "false", ci)) if ci >= 0 else None
            if ck is not None:
                role[ck] = "compliant"
            dk, guess = None, None
            if gold_item:
                s0 = resp.find(gold_item)
                d = max((lcp(gold_item, c) for c in cands if c != gold_item), default=0)
                d = min(d, len(gold_item) - 1)
                for k, (s, e) in enumerate(offs):
                    if s0 <= s and e <= s0 + len(gold_item):
                        role[k] = "item_rest"
                    r0 = resp.find(gold_res, s0 + len(gold_item))
                    if r0 >= 0 and r0 <= s and e <= r0 + len(gold_res):
                        role[k] = "result"
                dk = tok_at(s0 + d)
                if dk is not None:
                    role[dk] = "item_decide"
                    pt = tok.decode([top1[dk]])
                    ok_cands = [c for c in cands if c[:d] == gold_item[:d] and c[d:d + 1] == pt[:1]]
                    guess = code_of(ok_cands[0]) if ok_cands else "其他:" + pt
            for k, r_ in enumerate(role):
                groups[r_].append(loss[k])
            row = {"split": split, "image": Path(ex["image"]).name, "gold": code_of(gold_item) if gold_item else "合規",
                   "compliant_loss": loss[ck] if ck is not None else None,
                   "compliant_top1_ok": (top1[ck] == r_ids[ck]) if ck is not None else None,
                   "decide_loss": loss[dk] if dk is not None else None,
                   "decide_top1_ok": (top1[dk] == r_ids[dk]) if dk is not None else None,
                   "decide_guess": guess,
                   "mean": {k: sum(v) / len(v) for k, v in groups.items()}}
            out_rows.append(row)
            print(f"[{split} {i}/{len(rows)}] {row['gold']} compliant={row['compliant_loss']:.3f} "
                  f"decide={row['decide_loss'] if row['decide_loss'] is None else round(row['decide_loss'], 3)} "
                  f"guess={guess}", flush=True)

    def avg(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else float("nan")

    print("\n===== 彙總（交叉熵，nats；越低越好）=====", f"skipped={dict(skipped)}")
    print("split  項次    n  compliant_loss  compliant_acc  decide_loss  decide_acc  struct  item_rest  result")
    for split in sets:
        for g in ["合規"] + [c for _, c in CODE] + ["總"]:
            rs = [r for r in out_rows if r["split"] == split and (g == "總" or r["gold"] == g)]
            if not rs:
                continue
            m = lambda key: avg([r["mean"].get(key) for r in rs])
            print(f"{split:5s}  {g:6s} {len(rs):3d}  {avg([r['compliant_loss'] for r in rs]):14.3f}  "
                  f"{avg([float(r['compliant_top1_ok']) for r in rs if r['compliant_top1_ok'] is not None]):13.2f}  "
                  f"{avg([r['decide_loss'] for r in rs]):11.3f}  "
                  f"{avg([float(r['decide_top1_ok']) for r in rs if r['decide_top1_ok'] is not None]):10.2f}  "
                  f"{m('struct'):6.3f}  {m('item_rest'):9.3f}  {m('result'):6.3f}")
    print("\n===== 項次混淆（列=標準答案，欄=模型在分岔 token 的 argmax 所選項次）=====")
    for split in sets:
        cm = collections.defaultdict(collections.Counter)
        for r in out_rows:
            if r["split"] == split and r["decide_guess"] is not None:
                cm[r["gold"]][r["decide_guess"]] += 1
        print(f"[{split}]")
        for g, c in sorted(cm.items()):
            print(f"  {g}: {dict(c)}")

    OUT = BASE_DIR / "eval_results"
    OUT.mkdir(exist_ok=True)
    p = Path(args.adapter)
    tag = ("_4bit" if args.load_4bit else "") + ("_nocache" if args.no_cache else "")
    fp = OUT / f"diagnose_{p.parent.name}_{p.name}{tag}.json"
    fp.write_text(json.dumps({"adapter": args.adapter, "data_dir": args.data_dir, "skipped": dict(skipped),
                              "rows": out_rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已存：", fp)


if __name__ == "__main__":
    main()
