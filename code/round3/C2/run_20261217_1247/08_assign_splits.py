# -*- coding: utf-8 -*-
"""Assign whole documents (groups) to train/validation/holdout with exact 800/100/100 and source-stratified quotas."""
import json, random, collections
from pathlib import Path

RUN = Path(__file__).resolve().parent
rows = [json.loads(x) for x in (RUN / "07_selected_1000.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
OUT = RUN / "08_split_assign.json"
VAL_TARGET = {"wikipedia": 16, "wikinews": 10, "wikibooks": 12, "wikivoyage": 9, "wikiversity": 5,
              "python_docs": 16, "mdn": 11, "who": 9, "gongbao": 12}


def subset_sum(items, target, rng):
    """items list of (doc,size); return chosen or None via randomized DP."""
    it = list(items); rng.shuffle(it)
    dp = {0: []}
    for i, (d, s) in enumerate(it):
        if s > target: continue
        for v in list(dp.keys())[::-1]:
            nv = v + s
            if nv <= target and nv not in dp:
                dp[nv] = dp[v] + [i]
        if target in dp: break
    if target not in dp: return None
    return [it[i][0] for i in dp[target]]


def main():
    rng = random.Random(20261217)
    docs = collections.defaultdict(list)
    for r in rows: docs[r["doc_id"]].append(r)
    docsize = {d: len(v) for d, v in docs.items()}
    doc_kind = {d: v[0]["kind"] for d, v in docs.items()}
    assign = {}

    for kind, tgt in VAL_TARGET.items():
        kd = [(d, docsize[d]) for d in docsize if doc_kind[d] == kind]
        # try pick val subset, then holdout subset from rest
        for _ in range(2000):
            a = subset_sum(kd, tgt, rng)
            if a is None: continue
            rest = [x for x in kd if x[0] not in set(a)]
            b = subset_sum(rest, tgt, rng)
            if b is None: continue
            for d in a: assign[d] = "validation"
            for d in b: assign[d] = "holdout"
            break
        else:
            raise SystemExit("no subset for " + kind)

    for d in docsize:
        assign.setdefault(d, "train")
    c = collections.Counter(assign.values()); print("docs", c)
    rowc = collections.Counter()
    for d in docsize: rowc[assign[d]] += docsize[d]
    print("rows", rowc)
    ck = collections.Counter((doc_kind[d], assign[d]) for d in docsize)
    for k in VAL_TARGET: print(k, ck.get((k, "train"), 0), ck.get((k, "validation"), 0), ck.get((k, "holdout"), 0))
    assert rowc["train"] == 800 and rowc["validation"] == 100 and rowc["holdout"] == 100

    # write seq -> split
    for r in rows: r["split"] = assign[r["doc_id"]]
    with open(RUN / "08_split_assign.json", "w", encoding="utf-8") as f:
        json.dump({"doc_split": assign, "seq_split": {str(r["seq"]): r["split"] for r in rows}}, f, ensure_ascii=False)
    with open(RUN / "08_selected_with_split.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # print bucket distributions
    for sp in ["train", "validation", "holdout"]:
        ss = [r for r in rows if r["split"] == sp]
        print(sp, len(ss), collections.Counter(r["bucket"] for r in ss), collections.Counter(r["kind"] for r in ss))


if __name__ == "__main__":
    main()
