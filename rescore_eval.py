# -*- coding: utf-8 -*-
"""用 eval_metrics.py 目前的算法，重算 eval_results/ 內已有結果的分數（不需要 GPU）。
python rescore_eval.py   → 印出新舊項次分數對照，並寫 eval_results/rescored_summary.json（原結果檔不動）"""
import json
from pathlib import Path
from eval_metrics import metrics

D = Path(__file__).resolve().parent / "eval_results"
ORDER = [("checkpoint-165", "gemma3n-e2b-audit-lora-v10_checkpoint-165"), ("checkpoint-330", "gemma3n-e2b-audit-lora-v10_checkpoint-330"),
         ("checkpoint-495", "gemma3n-e2b-audit-lora-v10_checkpoint-495"), ("checkpoint-660", "gemma3n-e2b-audit-lora-v10_checkpoint-660"),
         ("checkpoint-825", "gemma3n-e2b-audit-lora-v10_checkpoint-825"), ("尾段 final", "gemma3n-e2b-audit-lora-v10-tail_final")]
out = {}
print("項次 F1：寫法小差異算對（新）/ 一字不差（舊）；exact = 整張項次完全一致率")
print("checkpoint".ljust(16) + "".join(f"{s:>22}" for s in ("val57", "ext_test", "combined")))
for label, stem in ORDER:
    rows = json.load(open(D / f"{stem}.json", encoding="utf-8"))["rows"]
    sets = {"val57": [r for r in rows if r["set"] == "val57"], "ext_test": [r for r in rows if r["set"] == "ext_test"], "combined": rows}
    out[label] = {k: metrics(v) for k, v in sets.items()}
    print(label.ljust(16) + "".join(f"  {out[label][k]['item_f1']:.3f}/{out[label][k]['item_f1_strict']:.3f} ex{out[label][k]['exact_match']:.2f}" for k in sets))
(D / "rescored_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
