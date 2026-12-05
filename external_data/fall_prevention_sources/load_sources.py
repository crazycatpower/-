"""讀取 sources.xlsx（第一個工作表，第一列為欄名），回傳 list[dict]。需要 pip install openpyxl"""
import os
import openpyxl

def load_sources():
    here = os.path.dirname(os.path.abspath(__file__))
    ws = openpyxl.load_workbook(os.path.join(here, "sources.xlsx"), read_only=True, data_only=True).worksheets[0]
    it = ws.iter_rows(values_only=True)
    head = [str(h).strip() if h is not None else "" for h in next(it)]
    out = []
    for r in it:
        if not r or r[0] in (None, ""):
            continue
        out.append({head[i]: ("" if v is None else str(v)) for i, v in enumerate(r) if i < len(head)})
    return out
