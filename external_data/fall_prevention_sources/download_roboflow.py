"""下載 sources.xlsx 中標「待下載」的 Roboflow 資料集 (YOLOv8 格式)。
用法:  pip install roboflow python-dotenv
       在 v8-dataset\.env 加一行:  ROBOFLOW_API_KEY=你的key
       python download_roboflow.py
       (也可改用環境變數 ROBOFLOW_API_KEY，環境變數優先)
注意: 每個專案取最新版本；若某專案沒有已產生的版本，會顯示錯誤並跳過，
      需到網頁 Generate 一個 version 後重跑。尚未實測。
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_sources import load_sources
from pathlib import Path
from dotenv import load_dotenv
from roboflow import Roboflow

# .env 放在 v8-dataset 根目錄 (與 app.py 共用)；不覆蓋已存在的環境變數
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

key = os.environ.get("ROBOFLOW_API_KEY")
if not key:
    sys.exit("找不到 ROBOFLOW_API_KEY：請在 v8-dataset\\.env 加入或設定環境變數")
rf = Roboflow(api_key=key)
here = os.path.dirname(os.path.abspath(__file__))
for row in load_sources():
    if row["狀態"] != "待下載":
        continue
    m = re.match(r"https://universe\.roboflow\.com/([^/]+)/([^/]+)", row["網址"])
    ws, proj = m.groups()
    out = os.path.join(here, row["id"])
    try:
        project = rf.workspace(ws).project(proj)
        versions = project.versions()
        ver = max(int(v.version) for v in versions)
        project.version(ver).download("yolov8", location=out)
        print("OK ", row["id"], "v%d" % ver)
    except Exception as e:
        print("FAIL", row["id"], e)
