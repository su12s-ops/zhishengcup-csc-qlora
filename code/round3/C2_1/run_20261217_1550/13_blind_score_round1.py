# -*- coding: utf-8 -*-
"""13_blind_score_round1: 汇总 40 个隔离盲答文件；先落盘哈希，再对照 C2 参考答案计分。

只做 exact_match / len_equal 的机械比对；不自动推导语义结论。
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"
BR = HERE / "12_blind_round1"


def main():
    inp = [json.loads(x) for x in (BR / "input.jsonl").read_text(encoding="utf-8").splitlines()]
    key = json.loads((BR / "key.json").read_text(encoding="utf-8"))
    allans = {}
    bad = []
    for b in range(1, 41):
        p = BR / f"answer_{b:02d}.json"
        if not p.exists(): bad.append(("missing", b)); continue
        js = json.loads(p.read_text(encoding="utf-8"))
        for it in js:
            bid = it.get("blind_id"); ans = it.get("answer")
            if not bid or ans is None: bad.append(("baditem", b)); continue
            allans[bid] = ans
    assert len(allans) == 1000, len(allans)
    assert set(allans) == {x["blind_id"] for x in inp}
    # hash the answer archive before scoring
    joined = "\n".join(f"{k}\t{allans[k]}" for k in sorted(allans))
    ah = hashlib.sha256(joined.encode()).hexdigest()
    (BR / "answers_flat.tsv").write_text(joined + "\n", encoding="utf-8")
    (BR / "answers.sha256.txt").write_text(ah, encoding="utf-8")
    (BR / "answers_manifest.json").write_text(json.dumps({"n": len(allans), "sha256": ah}, ensure_ascii=False), encoding="utf-8")

    rows = {}
    for s in ["train", "validation", "holdout"]:
        meta = {}
        for line in (C2 / f"11_release/{s}.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line); rows[x["id"]] = x
    out = []
    for it in inp:
        bid = it["blind_id"]; tid = key[bid]; ref = rows[tid]["text_correct"]; ans = allans[bid]
        out.append({"blind_id": bid, "id": tid, "exact_match": ans == ref, "len_equal": len(ans) == len(ref),
                    "answer_len": len(ans), "ref_len": len(ref)})
    (BR / "scores_basic.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    n = len(out); em = sum(x["exact_match"] for x in out)
    summ = {"n": n, "exact_match": em, "accuracy": round(em / n, 4), "mismatch": n - em,
            "len_mismatch": sum(not x["len_equal"] for x in out),
            "note": "AI 隔离盲答（独立子上下文，只给 blind_id+text_wrong）的一致率，不是模型成绩，也不是数据合格率。"}
    (BR / "scores_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
