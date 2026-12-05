# -*- coding: utf-8 -*-
"""
v13：用 QLoRA 微調 **Gemma 4 E2B-it**（google/gemma-4-E2B-it），資料是 finetune_data_v13/{train,val}.jsonl
（由 _v13_build/build_finetune_dataset_v13.py + resplit_v13.py 產生，只含墜落防止 1.01~1.08）。

【注意】這支腳本載入的是 Gemma 4（google/gemma-4-E2B-it），由 finetune_gemma4_v11.py 改寫而來（v13 只換資料夾）。
        （舊的 gemma4-e2b-audit-lora-v6/v9 資料夾，訓練 log 顯示實際載入的是 gemma-3n-E2B-it。）

和 v10 的差別（其餘照 v10：r=32、lr 5e-5、批次 1×累積 8、896px、只算答案段落的 loss）：
  1. 模型：Gemma4（AutoModelForImageTextToText）。對話格式是 <|turn>role\\n ... <turn|>，
     答案前的標記是 "<|turn>model\\n"（Gemma 3n 是 <start_of_turn>model）。system 角色原生支援。
  2. LoRA 只掛在語言模型：Gemma 4 的視覺／音訊塔用 Gemma4ClippableLinear（不是 nn.Linear），
     PEFT 會報 "Target module ... is not supported"，所以 target_modules 用 regex 限定 language_model。
  3. 不開思考模式（E2B/E4B 的模板預設就是關）；訓練與推論都不要傳 enable_thinking=True。
  4. train 990 列：每個 epoch 約 124 步，EPOCHS=3 共約 372 步。

環境（建議另開一個 conda 環境，別動 safety-bot，LINE Bot 還要用）：
  conda create -n gemma4 python=3.11 -y ; conda activate gemma4
  pip install -U "transformers>=5.6" "peft>=0.19" trl accelerate bitsandbytes datasets python-dotenv pillow
  （Gemma 4 需要較新的 transformers；v10 用的 5.0.0.dev0 載不了 gemma4。torch 請裝符合你 CUDA 的版本。）
  【KV 共用的坑】E2B/E4B 有 20 層共用前面層的 KV；舊版 transformers 在 use_cache=False（gradient checkpointing 會強制）
  時，共用層算出垃圾，訓練 loss 一開始就是 10~15。新版（5.5.2 以後）已修，所以要裝新版；
  開訓前腳本會比較 use_cache=True/False 的 loss，兩者差太多就直接停下來。

用法（一定要在 v8-dataset 資料夾執行，jsonl 的圖片路徑是相對這裡的）:
  cd D:\\--main\\v8-dataset
  python finetune_gemma4_v13.py
"""
import io
import json
import os
import re
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from dotenv import load_dotenv
load_dotenv()

import torch
from datasets import load_dataset
from PIL import Image, ImageOps
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

BASE_DIR = Path(__file__).resolve().parent
MODEL_ID = "google/gemma-4-E2B-it"
OUT_DIR = BASE_DIR / "gemma4-e2b-audit-lora-v13"
DATA_DIR = BASE_DIR / "finetune_data_v13"   # train 990 列 / val 28 列；違規不複製、每張原圖 5 個版本（只含墜落防止 1.01~1.08）

EPOCHS = 3
SAVE_STEPS = 50          # 約半個 epoch 存一次（124 步／epoch）；3 epoch 約 372 步存 7 次＋最後一步，全部保留供逐一評測
LEARNING_RATE = 5e-5
LORA_R = 32

# 只在語言模型的 attention / MLP 掛 LoRA（避開視覺／音訊塔的 Gemma4ClippableLinear）
LORA_TARGET_REGEX = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"

# 與 test_100_real_flow.py / test_100_noyolo_strict.py 的 SYSTEM_PROMPT 逐字一致（訓練、評測、推論一致）
SYSTEM_PROMPT = (
    "你是專業的工地職安稽核員。分析照片後只輸出 JSON："
    '{"compliant": true/false, "findings": [{"item":"項目名稱","result":"缺失描述"}]}'
    "，符合規定時 findings 為空陣列。"
)


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else BASE_DIR / p


def check_images():
    missing = []
    for name in ("train.jsonl", "val.jsonl"):
        seen = set()
        for line in open(DATA_DIR / name, encoding="utf-8"):
            if not line.strip():
                continue
            img = json.loads(line)["image"]
            if img in seen:
                continue
            seen.add(img)
            if not _abs(img).exists():
                missing.append(img)
    if missing:
        raise SystemExit(f"有 {len(missing)} 張圖找不到（例如 {missing[:3]}），請確認在 v8-dataset 執行")
    print("[check] 所有圖片都存在")


def build_conversation(example):
    # 只存路徑；實際開圖延後到 collate_fn（Arrow 放不了 PIL 物件）
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "image", "image_path": example["image"]},
            {"type": "text", "text": example["prompt"]},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": example["response"]}]},
    ]
    return {"messages": messages}


def main():
    check_images()
    import transformers, peft
    print(f"[env] transformers {transformers.__version__} / peft {peft.__version__} / torch {torch.__version__}")
    print("[gpu]", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "沒有 CUDA", flush=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["vision_tower", "audio_tower", "embed_vision", "embed_audio", "lm_head"],  # 名稱對不上也無妨
    )

    hf_token = os.getenv("HF_TOKEN") or None
    local_snapshot = next(
        (Path.home() / ".cache" / "huggingface" / "hub" / "models--google--gemma-4-E2B-it" / "snapshots").glob("*"),
        None,
    ) if (Path.home() / ".cache" / "huggingface" / "hub" / "models--google--gemma-4-E2B-it" / "snapshots").exists() else None
    load_id = str(local_snapshot) if local_snapshot else MODEL_ID
    load_kwargs = {"local_files_only": True} if local_snapshot else {"token": hf_token}
    print(f"[model-load] {load_id} ({'local' if local_snapshot else 'remote'})")

    processor = AutoProcessor.from_pretrained(load_id, **load_kwargs)
    model = AutoModelForImageTextToText.from_pretrained(
        load_id,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        **load_kwargs,
    )
    model.config.use_cache = False

    prior = sorted(OUT_DIR.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])) if OUT_DIR.exists() else []
    usable_checkpoint = next((c for c in reversed(prior) if (c / "trainer_state.json").exists()), None)
    if usable_checkpoint:
        print(f"[resume] 從 {usable_checkpoint} 完整續跑")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(usable_checkpoint), is_trainable=True)
    elif prior:
        print(f"[warm-start] {prior[-1]} 缺 trainer_state.json，只載入權重、重新起 optimizer/LR")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(prior[-1]), is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_R,
            lora_dropout=0.05,
            target_modules=LORA_TARGET_REGEX,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

    # gradient checkpointing 對 4-bit 凍結底座＋LoRA 是必需的；輸入沒有 grad，要掛 hook 讓重算能回傳梯度。
    # 與 v10 相同：只掛「文字 embedding」，避免 enable_input_require_grads 走訪視覺／音訊塔時出錯。
    def _text_only_require_grads(*_a, **_k):
        emb = model.get_input_embeddings()
        model._require_grads_hook = emb.register_forward_hook(lambda _m, _in, out: out.requires_grad_(True))

    for obj in {model, getattr(model, "base_model", None), getattr(model, "get_base_model", lambda: None)()}:
        if obj is not None:
            obj.enable_input_require_grads = _text_only_require_grads
    _text_only_require_grads()
    model.config.use_cache = False
    model.print_trainable_parameters()

    # 確認 LoRA 真的只掛在語言模型（PEFT 對「部分比對不到」不會報錯，要自己看）
    lora_names = [n for n, _ in model.named_modules() if n.endswith("lora_A.default")]
    bad = [n for n in lora_names if "vision" in n or "audio" in n]
    print(f"[lora] 掛上 {len(lora_names)} 個 LoRA 模組；其中視覺／音訊塔 {len(bad)} 個")
    assert lora_names and not bad, "LoRA 比對結果不對，請檢查 LORA_TARGET_REGEX 與模型的模組名稱"

    ds = load_dataset("json", data_files={"train": str(DATA_DIR / "train.jsonl"),
                                           "validation": str(DATA_DIR / "val.jsonl")})
    ds = ds.map(build_conversation, remove_columns=["image", "prompt", "response"])
    ds = ds.remove_columns([c for c in ("source",) if c in ds["train"].column_names])

    _MAX_SIDE = 896

    def _resize(img):
        w, h = img.size
        if max(w, h) <= _MAX_SIDE:
            return img
        s = _MAX_SIDE / max(w, h)
        return img.resize((int(w * s), int(h * s)))

    def _load_img(c):
        val = c.get("image_path") or c.get("image")
        if isinstance(val, dict):
            img = (Image.open(io.BytesIO(val["bytes"])) if val.get("bytes") else Image.open(_abs(val["path"]))).convert("RGB")
        else:
            img = Image.open(_abs(val)).convert("RGB")
        return _resize(ImageOps.exif_transpose(img))     # 依 EXIF 轉正，與 YOLO（cv2.imread）一致

    # completion-only 損失：把「<|turn>model\n」之前的全部（system、YOLO 清單、圖片 token）設成 -100，
    # 只在 JSON 答案（含結尾的 <turn|>）上算 loss。
    _RESP_TEMPLATE = processor.tokenizer.encode("<|turn>model\n", add_special_tokens=False)
    print("[template] 答案起點標記 token：", _RESP_TEMPLATE)

    def _find_last_subseq(ids, pat):
        n, m = len(ids), len(pat)
        for i in range(n - m, -1, -1):
            if ids[i:i + m] == pat:
                return i
        return -1

    _warned = {"mm": False}

    def collate_fn(examples):
        texts = [processor.apply_chat_template(e["messages"], tokenize=False, add_generation_prompt=False).strip()
                 for e in examples]
        images = [[_load_img(c) for m in e["messages"] for c in m["content"] if c.get("type") == "image"]
                  for e in examples]
        batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
        if "mm_token_type_ids" not in batch and not _warned["mm"]:
            print("[warn] processor 沒有回傳 mm_token_type_ids；若訓練時報缺這個欄位，請升級 transformers。")
            _warned["mm"] = True
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        for row in labels:
            cut = _find_last_subseq(row.tolist(), _RESP_TEMPLATE)
            if cut >= 0:
                row[: cut + len(_RESP_TEMPLATE)] = -100
            else:
                row[:] = -100        # 找不到答案起點就整列不算 loss（避免學到模板）
        assert (labels != -100).any(), "這個 batch 沒有任何答案 token，答案起點標記可能不對"
        batch["labels"] = labels
        return batch


    # ---- 開訓前檢查：use_cache True / False 的 loss 必須一致 ----
    # Gemma 4 E2B/E4B 有 KV 共用層；舊版 transformers 在 use_cache=False 時共用層會算錯（loss 10~15），
    # 而 gradient checkpointing 一定會用 use_cache=False。兩者差太多代表 transformers 版本太舊。
    _b = collate_fn([ds["train"][0]])
    _b = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in _b.items()}
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        l_cache = model(**_b, use_cache=True).loss.item()
        l_nocache = model(**_b, use_cache=False).loss.item()
    model.train()
    print(f"[check] 第一筆資料的 loss：use_cache=True {l_cache:.3f} / use_cache=False {l_nocache:.3f}")
    if abs(l_cache - l_nocache) > 0.3 or l_nocache > 8:
        raise SystemExit("use_cache=False 的 loss 和 use_cache=True 差太多（或高得離譜），"
                         "是 Gemma 4 KV 共用層的已知問題：請 pip install -U transformers（至少 5.6）後再跑。")

    steps_total = -(-len(ds["train"]) // 8) * EPOCHS
    WARMUP_STEPS = max(1, round(0.05 * steps_total))
    print(f"[plan] 訓練 {len(ds['train'])} 筆，約 {steps_total} 步，warmup {WARMUP_STEPS} 步")

    cfg = dict(
        output_dir=str(OUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        per_device_eval_batch_size=1,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=8,
        save_only_model=False,
        logging_steps=10,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        bf16=True,
        optim="adamw_torch_fused",
        report_to=[],
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=None,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    import dataclasses
    valid = {f.name for f in dataclasses.fields(SFTConfig)}
    for k in [k for k in cfg if k not in valid]:
        print(f"[warn] 目前的 TRL 不支援 SFTConfig 參數 {k}，已略過")
        del cfg[k]

    trainer = SFTTrainer(model=model, args=SFTConfig(**cfg), train_dataset=ds["train"],
                         eval_dataset=ds["validation"], data_collator=collate_fn)
    trainer.train(resume_from_checkpoint=str(usable_checkpoint) if usable_checkpoint else None)
    trainer.save_model(str(OUT_DIR / "final"))
    processor.save_pretrained(str(OUT_DIR / "final"))
    print("DONE", OUT_DIR / "final")


if __name__ == "__main__":
    main()
