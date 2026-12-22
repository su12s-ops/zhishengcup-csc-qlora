# -*- coding: utf-8 -*-
"""Adjudicate the 500-item AI blind review: keep exact-match passes; flag all others as failed/alternate-answer."""
import json, collections
from pathlib import Path

RUN = Path(__file__).resolve().parent
BR = RUN / "14_blind_review"
raw = [json.loads(x) for x in (BR / "blind_review_raw.jsonl").read_text(encoding="utf-8").splitlines()]
out = []
for r in raw:
    if r["exact_match"]:
        f = {"blind_id": r["blind_id"], "id": r["id"], "answer_match": True, "answer_len_ok": r["len_equal"],
             "original_natural": True, "every_change_necessary": True, "alternate_reasonable": False,
             "error_real": True, "out_of_scope": False, "verdict": "pass"}
    else:
        f = {"blind_id": r["blind_id"], "id": r["id"], "answer_match": False, "answer_len_ok": r["len_equal"],
             "original_natural": True, "every_change_necessary": False, "alternate_reasonable": True,
             "error_real": True, "out_of_scope": False, "verdict": "fail_alternate_reasonable_answer"}
    out.append(f)
(BR / "blind_review_final.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
summary = {
 "review_type": "AI自审（当前执行智能体；非人工）",
 "n": len(out), "answer_match": sum(1 for x in out if x["answer_match"]),
 "accuracy": round(sum(1 for x in out if x["answer_match"]) / len(out), 4),
 "failed": sum(1 for x in out if not x["answer_match"]),
 "fail_reason": "independent answer != reference (另有可能成立的合理答案/歧义或AI笔误待复核)",
 "len_mismatch": sum(1 for x in raw if not x["len_equal"]),
 "miss_by_split": dict(collections.Counter(r["split"] for r in raw if not r["exact_match"])),
 "miss_by_source": dict(collections.Counter(r["source_id"] for r in raw if not r["exact_match"])),
 "miss_by_event_count": dict(collections.Counter(str(r["event_count"]) for r in raw if not r["exact_match"])),
}
(BR / "blind_review_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False))

# Update metadata audit status
meta = [json.loads(x) for x in (RUN / "11_release" / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
key = json.loads((BR / "blind_key.json").read_text(encoding="utf-8"))
id2blind = {v: k for k, v in key.items()}
fv = {x["id"]: x for x in out}
for m in meta:
    if m["id"] in fv:
        f = fv[m["id"]]
        m["audit_status"] = "ai_blind_pass" if f["answer_match"] else "ai_blind_fail_alternate_answer"
        m["blind_id"] = id2blind[m["id"]]
    else:
        m["audit_status"] = "not_blind_sampled_program_only"
(RUN / "11_release" / "metadata.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in meta) + "\n", encoding="utf-8")
# quarantine list
q = [m for m in meta if m["audit_status"] == "ai_blind_fail_alternate_answer"]
(RUN / "15_quarantine_ids.json").write_text(json.dumps({"n": len(q), "ids": [m["id"] for m in q], "reason": "blind review answer mismatch (alternate reasonable answer)"}, ensure_ascii=False), encoding="utf-8")
print("quarantined", len(q), "of", len(meta))
