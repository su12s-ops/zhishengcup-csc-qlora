# -*- coding: utf-8 -*-
"""12_blind_round1: 为 C2.1 全量 1000 条生成隔离盲审输入（只含随机编号+输入句）。

- 固定种子 20261219，随机顺序
- 隐藏：参考、原文、候选字、错误位置、旧结论、文件名提示
- 40 批 x 25 条（建议批大小）
- 输出: 12_blind_round1/{input.jsonl,input.sha256.txt,key.json,batch_XX.json,manifest.json}
  答案文件 answer_XX.json 由隔离上下文（子智能体）写回，本脚本不写答案。
"""
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"
OUT = HERE / "12_blind_round1"
SEED = 20261219


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for s in ["train", "validation", "holdout"]:
        for line in (C2 / f"11_release/{s}.jsonl").read_text(encoding="utf-8").splitlines():
            rows.append(json.loads(line))
    assert len(rows) == 1000
    rng = random.Random(SEED)
    order = list(range(1000))
    rng.shuffle(order)
    recs = []
    for i, idx in enumerate(order):
        recs.append({"blind_id": "B%04d" % (i + 1), "text_wrong": rows[idx]["text_wrong"]})
    # NOTE: no source id, no seq, no file hint.
    with open(OUT / "input.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256((OUT / "input.jsonl").read_bytes()).hexdigest()
    (OUT / "input.sha256.txt").write_text(h, encoding="utf-8")
    key = {r["blind_id"]: rows[order[i]]["id"] for i, r in enumerate(recs)}
    (OUT / "key.json").write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
    for b in range(40):
        chunk = recs[b * 25:(b + 1) * 25]
        (OUT / f"batch_{b + 1:02d}.json").write_text(json.dumps(chunk, ensure_ascii=False), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps({
        "seed": SEED, "n": 1000, "batches": 40, "batch_size": 25,
        "input_sha256": h, "created_at": datetime.now().isoformat(),
        "note": "第一轮盲审输入：只有 blind_id + text_wrong。答案由隔离上下文的子智能体作答，先落盘后比对。"
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT, "sha", h[:16])
    print(json.dumps(recs[:2], ensure_ascii=False))


if __name__ == "__main__":
    main()
