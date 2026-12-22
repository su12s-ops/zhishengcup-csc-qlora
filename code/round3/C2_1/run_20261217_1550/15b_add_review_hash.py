# -*- coding: utf-8 -*-
"""15b: 给 16_review_ledger.jsonl 的每条补 review_evidence_sha256（与 18_quality_gate.review_hash 同式）。"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def review_hash(r):
    payload = "|".join(str(x) for x in [r["id"], r["text_wrong_sha256"], r["text_correct_sha256"],
                                          r["blind_answer"], r["exact_match"], r["reference_ok"], r["input_needs_edit"],
                                          r["every_change_necessary"], r["alternative_reasonable"], r["error_real"],
                                          r["scope_ok"], r["label_ok"], r["round2_decision"], r["state"]])
    return hashlib.sha256(payload.encode()).hexdigest()


ledger = [json.loads(x) for x in (HERE / "16_review_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
for r in ledger:
    r["review_evidence_sha256"] = review_hash(r)
with open(HERE / "16_review_ledger.jsonl", "w", encoding="utf-8") as f:
    for r in ledger: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("added", len(ledger))
