# -*- coding: utf-8 -*-
"""Merge C1-approved word-confusion rules into C2 confusion_pairs (with source marker)."""
import json, re
from pathlib import Path

RUN = Path(__file__).resolve().parent
D = RUN / "05_generators_data"
cp = D / "confusion_pairs.jsonl"
cur = [json.loads(x) for x in cp.read_text(encoding="utf-8").splitlines() if x.strip()]
seen = {(x["correct"], x["wrong"]) for x in cur}
c1 = Path(__file__).resolve().parents[3].joinpath(r"round3\C\run_20261217_01\release\rules.jsonl")
add = 0
for line in c1.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if r.get("k") != "word": continue
    a, b = r.get("a", ""), r.get("b", "")
    if len(a) < 2 or len(a) != len(b) or (a, b) in seen: continue
    seen.add((a, b)); add += 1
    cur.append({"correct": a, "wrong": b, "accept": re.escape(a),
                "note": "C1 已审 word 规则（词例）。", "source": "c1_word_rule"})
with open(cp, "w", encoding="utf-8") as f:
    for x in cur: f.write(json.dumps(x, ensure_ascii=False) + "\n")
print("added", add, "total", len(cur))
