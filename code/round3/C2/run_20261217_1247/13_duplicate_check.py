# -*- coding: utf-8 -*-
"""Cross-set near-duplicate audit using C1 definitions (reused, stated explicitly).

norm: NFKC+lower; strip everything outside 一-龥a-z0-9.
mask: C1 dedup.mask regex substitutions.
score: rapidfuzz.fuzz.ratio(norm), Jaccard(3-grams(norm)), ratio(mask(norm)).
Any of the three reaching its threshold independently triggers review (no prerequisite metric).
"""
import json, re, unicodedata, collections
from pathlib import Path
from rapidfuzz.fuzz import ratio

RUN = Path(__file__).resolve().parent

MASK_RE = re.compile('市级以上|省级以上|县级以上|各级|[一二三四五六七八九十百千万]+|市场监督管理|行业主管|行政主管|主管|监督管理|行政管理|监督检查|监督工作|人民政府|管理部门|有关部门|相关部门|有关单位|生产经营单位|工作机构|经办机构|工作人员|从业人员|相关人员|申请人|当事人|经营者|保险公司|证券公司|金融机构|代理机构|评估机构|申请机构|服务机构|生产企业|管理机构|有关规定|相关规定|有关要求|法律法规|行政法规')
THRESH = {"orig": 78, "mask": 82, "jac3": 0.48}


def norm(t):
    return re.sub('[^一-龥a-z0-9]', '', unicodedata.normalize('NFKC', t).lower())


def mask(t):
    return MASK_RE.sub('@', t)


def grams(s):
    return {s[i:i + 3] for i in range(len(s) - 2)}


def load(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def main():
    sets = {}
    for sp in ["train", "validation", "holdout"]:
        rs = load(RUN / "11_release" / f"{sp}.jsonl")
        sets[sp] = [(r["id"], r["text_wrong"], r["text_correct"]) for r in rs]
    sets["dev"] = [(r["id"], r["text_wrong"], r["text_correct"]) for r in load(RUN.parents[2] / "data/dev.jsonl")]
    # old holdout: C1 release holdout (plan carried prior holdout), plus round2 B / old data holdouts if exist
    old1 = load(RUN.parents[1] / "C" / "run_20261217_01" / "release" / "holdout.jsonl")
    sets["c1_holdout"] = [(r["id"], r["text_wrong"], r["text_correct"]) for r in old1]
    p2 = RUN.parents[2] / "round2" / "B" / "holdout.jsonl"
    if p2.exists():
        sets["r2B_holdout"] = [(r["id"], r["text_wrong"], r["text_correct"]) for r in load(p2)]
    p3 = RUN.parents[2] / "data" / "holdout" / "holdout.jsonl"
    if p3.exists():
        sets["v1_holdout"] = [(r["id"], r["text_wrong"], r["text_correct"]) for r in load(p3)]

    # flatten canonical "texts": input and answer (dedup exact separately by string)
    def flat(sp):
        out = []
        for id_, w, c in sets[sp]:
            out.append((id_ + "|W", w)); out.append((id_ + "|C", c))
        return out

    from rapidfuzz.process import cdist
    import numpy as np

    hits = []
    pairs_to_check = []
    cur = ["train", "validation", "holdout"]
    for i in range(3):
        for j in range(i + 1, 3): pairs_to_check.append((cur[i], cur[j]))
    for s in cur: pairs_to_check.append((s, "dev"))
    for s in cur: pairs_to_check.append((s, "c1_holdout"))
    for s in cur:
        for o in ["r2B_holdout", "v1_holdout"]:
            if o in sets: pairs_to_check.append((s, o))

    total_pairs = 0
    for a, b in pairs_to_check:
        A = flat(a); B = flat(b)
        an = [norm(x[1]) for x in A]; bn = [norm(x[1]) for x in B]
        am = [mask(x) for x in an]; bm = [mask(x) for x in bn]
        ra = cdist(an, bn, scorer=ratio, workers=-1)
        rm = cdist(am, bm, scorer=ratio, workers=-1)
        total_pairs += ra.size
        # Jaccard on trigrams: loop only where fast check candidates? must be independent -> compute all from bitsets
        # use Python int bitmask over global trigram vocabulary for speed
        vocab = {}
        def enc(s):
            v = 0
            for g in grams(s):
                k = vocab.setdefault(g, len(vocab))
                v |= 1 << k
            return v
        av = [enc(x) for x in an]; bv = [enc(x) for x in bn]
        # loop pairs; use (a&b).bit_count()/or count
        for i in range(len(A)):
            if len(an[i]) < 1: continue
            for j in range(len(B)):
                inter = (av[i] & bv[j]).bit_count()
                union = (av[i] | bv[j]).bit_count()
                jac = inter / union if union else 0
                o = ra[i, j]; m = rm[i, j]
                if o >= THRESH["orig"] or m >= THRESH["mask"] or jac >= THRESH["jac3"]:
                    hits.append({"a": a, "b": b, "a_id": A[i][0], "b_id": B[j][0], "orig": round(float(o), 1),
                                 "mask": round(float(m), 1), "jac3": round(jac, 3),
                                 "triggers": [k for k, v in [("orig", o >= 78), ("mask", m >= 82), ("jac3", jac >= 0.48)] if v]})
    out = {"pairs_checked": total_pairs, "hits": len(hits), "examples": hits[:30],
           "thresholds": THRESH, "note": "三阈值独立触发，无前置条件"}
    (RUN / "13_duplicate_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["pairs_checked", "hits"]}))
    print(json.dumps(hits[:10], ensure_ascii=False))
    return 0 if not hits else 1


if __name__ == "__main__":
    raise SystemExit(main())
