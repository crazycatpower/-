# -*- coding: utf-8 -*-
"""
v13 一條龍：訓練 → 評測（Gemma 4 + LoRA，val 28 張）。

執行順序：
  ① 訓練（finetune_gemma4_v13.py）
  ② 存好的 YOLO 清單版（test_v13_val.py）：final 先測，其他 checkpoint 由步數大到小，最後印出並排比較表
  ③ 即時跑 YOLO 版（test_v13_val_live.py）：預設只測 final（--live all 測全部、--live none 不測）

用法（v8-dataset 資料夾、gemma4 環境）：
  python run_v13_all.py                    訓練 + 全部評測
  python run_v13_all.py --skip-train       只評測（訓練已完成，或想補測）
  python run_v13_all.py --live all         即時 YOLO 版也測每個 checkpoint
  python run_v13_all.py --live none        不跑即時 YOLO 版（沒裝 ultralytics / best.pt 時用）
  python run_v13_all.py --bf16             評測改用 bf16 底座（預設 4-bit，與訓練一致；bf16 會和訓練不一致，分數會失真）

- 訓練中斷（斷電、當機）時直接重跑本指令，訓練腳本會從最後的 checkpoint 接續。
- 每個步驟的輸出同時寫進 run_v13_all.log。
- 某個評測失敗不會中斷後面的步驟，最後會列出失敗的項目；訓練失敗（含開訓前的 use_cache 檢查沒過）則停止，不做評測。
- 評測結果在 eval_results/：<資料夾>_<checkpoint>.json（存好的 YOLO 版）與 …_live.json（即時 YOLO 版）。
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT_DIR_NAME = "gemma4-e2b-audit-lora-v13"
TRAIN = "finetune_gemma4_v13.py"
LOG = BASE / "run_v13_all.log"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd, title):
    log(f"開始：{title}\n    {' '.join(cmd)}")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, cwd=BASE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush()
            lf.write(line); lf.flush()
        p.wait()
    log(f"結束：{title}，退出碼 {p.returncode}，耗時 {(time.time() - t0) / 60:.1f} 分")
    return p.returncode == 0


def adapters():
    root = BASE / OUT_DIR_NAME
    cks = sorted((d for d in root.glob("checkpoint-*") if re.fullmatch(r"checkpoint-\d+", d.name)),
                 key=lambda d: int(d.name.split("-")[1]))
    out = [d for d in cks + [root / "final"] if (d / "adapter_config.json").exists()]
    return [f"{d.parent.name}/{d.name}" for d in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--live", choices=["final", "all", "none"], default="final")
    ap.add_argument("--bf16", action="store_true", help="評測改用 bf16 底座（預設是 4-bit，與 QLoRA 訓練一致）")
    args = ap.parse_args()
    py = sys.executable
    failed = []

    if not args.skip_train:
        if not run([py, TRAIN], "訓練"):
            log("訓練失敗，停止（修好後重跑本指令會從最後的 checkpoint 接續）。")
            raise SystemExit(1)

    ads = adapters()
    if not ads:
        raise SystemExit(f"{OUT_DIR_NAME} 裡找不到可評測的 adapter（需有 adapter_config.json）")
    log("要評測的 adapter：" + "、".join(a.split("/")[-1] for a in ads))
    (BASE / "eval_results").mkdir(exist_ok=True)

    final = [a for a in ads if a.endswith("/final")]
    others = [a for a in ads if not a.endswith("/final")][::-1]      # 步數大的先測
    extra = [] if args.bf16 else ["--load-4bit"]      # 訓練是 4-bit 底座，評測也要 4-bit 才一致

    # ② 存好的 YOLO 清單版：一次載入底座，一次只留一個 adapter 在 GPU，最後印並排比較表
    if not run([py, "test_v13_val.py", *final, *others, *extra], "存好的 YOLO 清單版"):
        failed.append("存好的 YOLO 清單版")

    # ③ 即時跑 YOLO 版
    if args.live != "none":
        targets = final if args.live == "final" else final + others
        if targets and not run([py, "test_v13_val_live.py", *targets, *extra], "即時跑 YOLO 版"):
            failed.append("即時跑 YOLO 版（常見原因：沒裝 ultralytics，或 benchmark.py 旁沒有真正的 best.pt）")

    log("全部完成。" if not failed else "完成，但有失敗項目：" + "；".join(failed))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
