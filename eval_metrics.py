# -*- coding: utf-8 -*-
"""評分共用模組：test_val57.py 與 test_v10_val_ext.py 都從這裡算指標，兩邊的算法保證一致。

兩種算法：
  1) 整張二分類：模型輸出有 findings = 違規。accuracy 不含解析失敗；accuracy_strict 把解析失敗當錯。
  2) 項次層級：item 去掉結尾的「，」「。」空白後比對集合，算 micro precision/recall/F1 與整張完全一致率。
     - item_* / exact_match：模型寫出的項次若「不在標準項次內」，但與某個標準項次非常像（相似度 ≥ 0.85，且比第二像的高 0.10 以上），
       視為寫法小差異（錯字、多一個字、少一個「進行」），換成該標準項次再比。標準項次本身不會被換，所以兩個真的不同的項次不會被併在一起。
     - item_*_strict / exact_match_strict：一字不差才算（舊算法）。
"""
import collections
import difflib
import json
from pathlib import Path

FUZZY_MIN = 0.85      # 與最像標準項次的相似度下限
FUZZY_MARGIN = 0.10   # 要比第二像的標準項次高出多少，避免在兩個相近條文之間亂猜


def norm_item(s):
    return (s or "").strip().rstrip("，,。;； ")


_STD = None


def standard_items():
    """標準項次集合：取自 finetune_data_v10 / v11 / v12 的 train/val/test_external 標註聯集（v12 起含 1.05）。
    只用來把「寫法有小差異的預測」換成標準項次；標準答案本身不會被換，所以舊版本的分數不受影響。"""
    global _STD
    if _STD is None:
        root = Path(__file__).resolve().parent
        std = set()
        for ver in ("v10", "v11", "v12"):
            base = root / f"finetune_data_{ver}"
            for name in ("train", "val", "test_external"):
                f = base / f"{name}.jsonl"
                if f.exists():
                    for line in open(f, encoding="utf-8"):
                        for x in json.loads(json.loads(line)["response"]).get("findings", []):
                            if norm_item(x.get("item")):
                                std.add(norm_item(x["item"]))
        _STD = sorted(std)
    return _STD


def canon_item(it):
    """不在標準項次內、但與某個標準項次非常像 → 換成該標準項次；其餘原樣。"""
    std = standard_items()
    if not it or it in std or not std:
        return it
    sc = sorted(((difflib.SequenceMatcher(None, it, x).ratio(), x) for x in std), reverse=True)
    if sc[0][0] >= FUZZY_MIN and (len(sc) < 2 or sc[0][0] - sc[1][0] >= FUZZY_MARGIN):
        return sc[0][1]
    return it


def gt_of(resp_json_str):
    """標準答案 → (是否違規, 項次集合)"""
    import json
    d = json.loads(resp_json_str)
    return bool(d.get("findings")), {norm_item(f.get("item")) for f in d.get("findings", [])}


def pred_items(data):
    return {norm_item(f.get("item")) for f in (data or {}).get("findings", []) if isinstance(f, dict)}


def status_of(pred, gt):
    if pred is None:
        return "PARSE_ERROR"
    if pred and gt:
        return "TP"
    if not pred and not gt:
        return "TN"
    return "FP" if pred else "FN"


def metrics(rows):
    """rows 每筆需有 status、gt_items、pred_items。"""
    n = len(rows)
    c = collections.Counter(r["status"] for r in rows)
    tp, tn, fp, fn, err = c["TP"], c["TN"], c["FP"], c["FN"], c["PARSE_ERROR"]
    parsed = tp + tn + fp + fn
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    def item_scores(canon):
        itp = ifp = ifn = exact = 0
        for r in rows:
            g = set(r["gt_items"])
            p = {canon_item(x) for x in r["pred_items"]} if canon else set(r["pred_items"])
            itp += len(g & p); ifp += len(p - g); ifn += len(g - p)
            exact += (g == p and r["status"] != "PARSE_ERROR")
        ip_ = itp / (itp + ifp) if itp + ifp else 0
        ir_ = itp / (itp + ifn) if itp + ifn else 0
        f_ = 2 * ip_ * ir_ / (ip_ + ir_) if ip_ + ir_ else 0
        return ip_, ir_, f_, exact
    ip, ir, if1, exact = item_scores(True)
    sp, sr, sf1, sexact = item_scores(False)
    return {
        "n": n, "errors": err, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": round((tp + tn) / parsed, 4) if parsed else 0,
        "accuracy_strict": round((tp + tn) / n, 4) if n else 0,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0,
        "item_precision": round(ip, 4), "item_recall": round(ir, 4),
        "item_f1": round(if1, 4),
        "exact_match": round(exact / n, 4) if n else 0,
        "item_precision_strict": round(sp, 4), "item_recall_strict": round(sr, 4), "item_f1_strict": round(sf1, 4),
        "exact_match_strict": round(sexact / n, 4) if n else 0,
    }


def per_item_recall(rows):
    hit, tot = collections.Counter(), collections.Counter()
    for r in rows:
        for it in r["gt_items"]:
            tot[it] += 1
            hit[it] += it in {canon_item(x) for x in r["pred_items"]}
    return {it: [hit[it], tot[it]] for it in sorted(tot, key=lambda k: -tot[k])}


# ---- 項次編號對照（看混淆表用；只在報告中使用，不影響上面的分數）----
CODE_PREFIX = [("於高差2公尺以上之工作場所", "1.01"), ("於高差2公尺以上之處所", "1.02"), ("於石綿板", "1.03"),
               ("於高差超過1.5公尺", "1.04"), ("高差超過2層樓", "1.05"), ("使用移動式起重機", "1.06"),
               ("護欄高度", "1.08"), ("於2公尺以上", "2m+")]


def code_of(item):
    for pre, c in CODE_PREFIX:
        if (item or "").startswith(pre):
            return c
    return (item or "")[:8] or "?"


def item_confusion(rows):
    """列=標準答案項次編號，欄=預測項次編號（合規→'無'；抓不到→'無'）。每張圖：標準答案 vs 預測各取集合比對，
    同時有的算對角線；標準有、預測沒有的，預測集合裡每個多出的項次各記一次，沒有多出的記 '無'。"""
    cm = collections.defaultdict(collections.Counter)
    for r in rows:
        g = {code_of(x) for x in r["gt_items"]} or {"合規"}
        p = {code_of(canon_item(x)) for x in r["pred_items"]} or {"無"}
        for gi in g:
            if gi in p:
                cm[gi][gi] += 1
            else:
                for pi in (p - g) or {"無"}:
                    cm[gi][pi] += 1
    return {k: dict(v) for k, v in sorted(cm.items())}


def _norm_result(s):
    return (s or "").strip().rstrip("，,。;； ")


def result_scores(rows):
    """可選：result（缺失描述）評分。只在「項次已命中」的那些 finding 上比對 result 是否一字不差
    （去掉結尾標點）。這是確定性比對；語意層面的比對（LLM 裁判）沒有做。"""
    hit = exact = 0
    for r in rows:
        try:
            gt = {norm_item(f.get("item")): _norm_result(f.get("result"))
                  for f in json.loads(r["gt_response"]).get("findings", [])}
            s_, e_ = r["output"].find("{"), r["output"].rfind("}")
            pred = {canon_item(norm_item(f.get("item"))): _norm_result(f.get("result"))
                    for f in json.loads(r["output"][s_:e_ + 1]).get("findings", []) if isinstance(f, dict)}
        except Exception:
            continue
        for it, res in gt.items():
            if it in pred:
                hit += 1
                exact += (pred[it] == res)
    return {"item_hit": hit, "result_exact": exact, "result_exact_rate": round(exact / hit, 4) if hit else None}
