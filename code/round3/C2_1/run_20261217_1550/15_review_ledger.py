# -*- coding: utf-8 -*-
"""15_review_ledger: 合并第一轮盲答与第二轮对照复核 → 1000 条逐条审核台账。

字段：blind_answer, exact_match, scope_ok, reference_ok, input_needs_edit, per_edit_checks,
      alternatives, plausible, decision, reason, review_round 等。
规则（人工设定、逐条依据来自两轮 AI 复核字段，不用 exact_match 直接推其它字段）：
  - protected_true（07 audit）→ reannotate（原句可用，注错误改到专名，须重新注错）
  - 有效样本（由第二轮 7 个判断字段 AND 组合）→ accept_asis
  - 第二轮 decision == pending → pending
  - 其余 → reject
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"


def main():
    meta = {m["id"]: m for m in (json.loads(x) for x in (C2 / "11_release/metadata.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = {}
    for s in ["train", "validation", "holdout"]:
        for line in (C2 / f"11_release/{s}.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line); rows[x["id"]] = x
    key = json.loads((HERE / "12_blind_round1/key.json").read_text(encoding="utf-8"))
    inv = {v: k for k, v in key.items()}
    scores = {x["blind_id"]: x for x in (json.loads(l) for l in (HERE / "12_blind_round1/scores_basic.jsonl").read_text(encoding="utf-8").splitlines())}
    answers = {}
    for line in (HERE / "12_blind_round1/answers_flat.tsv").read_text(encoding="utf-8").splitlines():
        b, _, t = line.partition("\t"); answers[b] = t
    r2 = {}
    for b in range(1, 41):
        for x in json.loads((HERE / "14_review_round2" / f"round2_out_{b:02d}.json").read_text(encoding="utf-8")):
            r2[x["blind_id"]] = x
    pt = set(json.loads((HERE / "07_protection_audit.json").read_text(encoding="utf-8"))["protected_true_ids"])

    def is_valid(i, x):
        if not x.get("reference_ok") or not x.get("scope_ok"):
            return False
        if meta[i]["event_count"] == 0:  # 正确句：不需要改，原样输出
            return not x.get("input_needs_edit")
        return bool(x.get("input_needs_edit") and x.get("every_change_necessary") and
                    (not x.get("alternative_reasonable")) and x.get("error_real") and x.get("label_ok"))

    out = []
    for i, m in meta.items():
        bid = inv[i]; x = r2[bid]; sc = scores[bid]
        valid = is_valid(i, x) and i not in pt
        if i in pt:
            state = "reannotate"
        elif valid:
            state = "accept_asis"
        elif x.get("decision") == "pending":
            state = "pending"
        else:
            state = "reject"
        rec = {
            "id": i, "blind_id": bid, "split": m["split"], "source_id": m["source_id"],
            "text_wrong": rows[i]["text_wrong"], "text_correct": rows[i]["text_correct"],
            "text_wrong_sha256": m["text_wrong_sha256"], "text_correct_sha256": m["text_correct_sha256"],
            "blind_answer": answers[bid], "exact_match": bool(sc["exact_match"]), "len_equal": bool(sc["len_equal"]),
            "review_round": 2,
            "reference_ok": bool(x.get("reference_ok")), "input_needs_edit": bool(x.get("input_needs_edit")),
            "every_change_necessary": bool(x.get("every_change_necessary")),
            "alternative_reasonable": bool(x.get("alternative_reasonable")),
            "error_real": bool(x.get("error_real")), "scope_ok": bool(x.get("scope_ok")),
            "label_ok": bool(x.get("label_ok")), "round2_decision": x.get("decision"),
            "reason": x.get("reason", ""), "protected_true": i in pt,
            "state": state,
            "state_rule": ("protected_true→reannotate" if i in pt else
                           ("fields_valid→accept_asis" if state == "accept_asis" else
                            ("round2_pending→pending" if state == "pending" else "round2_reject→reject"))),
        }
        # per_edit_checks / alternatives 只能是显式复核结论，不自动填
        rec["per_edit_checks"] = ({"every_change_necessary": rec["every_change_necessary"]} if m["event_count"] else None)
        rec["alternatives"] = [rec["blind_answer"]] if rec["alternative_reasonable"] else []
        rec["plausible"] = rec["error_real"]
        out.append(rec)

    with open(HERE / "16_review_ledger.jsonl", "w", encoding="utf-8") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {
        "n": len(out), "state_counts": dict(Counter(r["state"] for r in out)),
        "exact_match": sum(r["exact_match"] for r in out),
        "exact_match_rate": round(sum(r["exact_match"] for r in out) / len(out), 4),
        "field_true": {k: sum(1 for r in out if r[k]) for k in
                       ["reference_ok", "input_needs_edit", "every_change_necessary", "alternative_reasonable",
                        "error_real", "scope_ok", "label_ok"]},
        "note": "第一轮是隔离上下文盲答（1000条、40批）；第二轮是可见参考答案的对照复核（AI）。不是人工。",
    }
    (HERE / "16_review_ledger_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
