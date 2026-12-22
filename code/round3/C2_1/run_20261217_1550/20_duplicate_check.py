# -*- coding: utf-8 -*-
"""20_duplicate_check: C2.1 partial 的跨集近重复复核（三阈值独立触发，无共同前置）。
原样沿用 C1 定义: norm=NFKC+lower+去非汉/字母数字; mask=C1 mask; rapidfuzz ratio; 3-gram Jaccard。
"""
import json
import re
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REL = HERE / "19_release_partial_v1"
MASK_RE = re.compile('市级以上|省级以上|县级以上|各级|[一二三四五六七八九十百千万]+|市场监督管理|行业主管|行政主管|主管|监督管理|行政管理|监督检查|监督工作|人民政府|管理部门|有关部门|相关部门|有关单位|生产经营单位|工作机构|经办机构|工作人员|从业人员|相关人员|申请人|当事人|经营者|保险公司|证券公司|金融机构|代理机构|评估机构|申请机构|服务机构|生产企业|管理机构|有关规定|相关规定|有关要求|法律法规|行政法规')
THRESH = {"orig": 78, "mask": 82, "jac3": 0.48}


def norm(t): return re.sub('[^一-龥a-z0-9]', '', unicodedata.normalize('NFKC', t).lower())
def mask(t): return MASK_RE.sub('@', t)
def grams(s): return {s[i:i + 3] for i in range(len(s) - 2)}


def main():
    rows = []
    for s in ["train", "validation", "holdout"]:
        for line in (REL / f"{s}.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line); rows.append((s, x["id"], x["text_wrong"], x["text_correct"]))
    texts = []
    for s, i, w, c in rows:
        texts.append((s + "|" + i + "|W", w)); texts.append((s + "|" + i + "|C", c))
    dev = [json.loads(x) for x in (ROOT / "data/dev.jsonl").read_text(encoding="utf-8").splitlines()]
    for d in dev:
        texts.append(("dev|" + d["id"] + "|W", d["text_wrong"])); texts.append(("dev|" + d["id"] + "|C", d["text_correct"]))
    ns = [norm(t[1]) for t in texts]
    ms = [mask(x) for x in ns]
    vocab = {}
    bits = []
    for s in ns:
        v = 0
        for g in grams(s):
            v |= 1 << vocab.setdefault(g, len(vocab))
        bits.append(v)

    hits = []
    n = len(texts)
    # for speed: rapidfuzz matrix for orig/mask
    from rapidfuzz.process import cdist
    ro = cdist(ns, ns, scorer=fuzz.ratio, workers=-1)
    rm = cdist(ms, ms, scorer=fuzz.ratio, workers=-1)
    for i in range(n):
        for j in range(i + 1, n):
            if texts[i][0].split("|")[1] == texts[j][0].split("|")[1]:
                continue  # 同一条样本的 W/C 自身配对不构成重复
            o = ro[i, j]; m = rm[i, j]; jac = (bits[i] & bits[j]).bit_count() / max(1, (bits[i] | bits[j]).bit_count())
            if o >= THRESH["orig"] or m >= THRESH["mask"] or jac >= THRESH["jac3"]:
                hits.append({"a": texts[i][0], "b": texts[j][0], "orig": round(float(o), 1), "mask": round(float(m), 1),
                             "jac3": round(jac, 3),
                             "triggers": [k for k, v in [("orig", o >= 78), ("mask", m >= 82), ("jac3", jac >= 0.48)] if v]})
    out = {"pairs_checked": n * (n - 1) // 2, "hits": len(hits), "examples": hits[:20], "thresholds": THRESH}
    # 按 id 对聚合（去重同一 id 对的 4 种 W/C 组合）
    agg = {}
    for h in hits:
        a = h["a"].split("|")[1]; b = h["b"].split("|")[1]
        k = tuple(sorted((a, b)))
        if k not in agg: agg[k] = {"a_id": k[0], "b_id": k[1], "orig_max": 0, "mask_max": 0, "jac3_max": 0, "triggers": set()}
        agg[k]["orig_max"] = max(agg[k]["orig_max"], h["orig"]); agg[k]["mask_max"] = max(agg[k]["mask_max"], h["mask"])
        agg[k]["jac3_max"] = max(agg[k]["jac3_max"], h["jac3"]); agg[k]["triggers"] |= set(h["triggers"])
    idpairs = [dict(v, triggers=sorted(v["triggers"])) for v in agg.values()]
    out["id_pair_hits"] = idpairs
    out["id_pair_count"] = len(idpairs)
    (HERE / "20_duplicate_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"pairs_checked": out["pairs_checked"], "hits": out["hits"]}))
    return 0 if not hits else 1


if __name__ == "__main__":
    raise SystemExit(main())
