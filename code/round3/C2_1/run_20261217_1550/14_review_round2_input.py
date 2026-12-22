# -*- coding: utf-8 -*-
"""14_review_round2_input: 第二轮「对照复核」输入（可见 text_correct 与第一轮盲答；独立上下文）。"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"
BR = HERE / "12_blind_round1"
OUT = HERE / "14_review_round2"
OUT.mkdir(exist_ok=True)


def main():
    key = json.loads((BR / "key.json").read_text(encoding="utf-8"))  # blind_id -> id
    answers = {}
    for line in (BR / "answers_flat.tsv").read_text(encoding="utf-8").splitlines():
        b, _, t = line.partition("\t"); answers[b] = t
    rows = {}
    for s in ["train", "validation", "holdout"]:
        for line in (C2 / f"11_release/{s}.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line); rows[x["id"]] = x
    for b in range(1, 41):
        inp = json.loads((BR / f"batch_{b:02d}.json").read_text(encoding="utf-8"))
        out = []
        for it in inp:
            bid = it["blind_id"]; i = key[bid]
            out.append({"blind_id": bid, "id": i, "text_wrong": rows[i]["text_wrong"],
                        "text_correct": rows[i]["text_correct"], "blind_answer": answers[bid]})
        (OUT / f"round2_input_{b:02d}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("wrote", 40, "round2 inputs")


if __name__ == "__main__":
    main()
