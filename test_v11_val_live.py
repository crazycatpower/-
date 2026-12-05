# -*- coding: utf-8 -*-
"""v11 評測（即時跑 YOLO 版）：用法與 test_v11_val.py 相同，只是 YOLO 清單改成現場用 best.pt 重算。
  python test_v11_val_live.py gemma4-e2b-audit-lora-v11/final
需要：gemma4 環境裝 ultralytics，且 benchmark.py 同資料夾有真正的 best.pt（可從 _v10_build\\best.pt 複製）。
結果檔名會加 _live，不會蓋掉 test_v11_val.py 的結果。"""
from test_v11_val import main

if __name__ == "__main__":
    main(live_yolo=True)
