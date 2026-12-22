# -*- coding: utf-8 -*-
"""17_disposition: 旧 1000 条的 ID/哈希/来源/原划分/旧状态→新状态 去向映射 + 处置统计。

输出: 17_disposition.jsonl, 17_disposition_summary.json
"""
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"


def disposition(r):
    if r.get("state_rule") == "near_duplicate_dropped": return "淘汰"
    st = r["state"]
    if st == "accept_asis": return "原样保留"
    if st == "reannotate": return "重新注错"
    if st == "pending": return "待定"
    # reject
    if not r["reference_ok"]: return "换原句"
    if r["alternative_reasonable"]: return "换原句"
    if not r["scope_ok"]: return "重新注错"
    if not r["every_change_necessary"]: return "重新注错"
    return "淘汰"


def main():
    ledger = [json.loads(x) for x in (HERE / "16_review_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    meta = {m["id"]: m for m in (json.loads(x) for x in (C2 / "11_release/metadata.jsonl").read_text(encoding="utf-8").splitlines())}
    oldraw = {r["id"]: r for r in (json.loads(x) for x in (C2 / "14_blind_review/blind_review_raw.jsonl").read_text(encoding="utf-8").splitlines())}

    out = []
    for r in ledger:
        m = meta[r["id"]]
        o = oldraw.get(r["id"])
        if o is None: oldblind = ""
        else: oldblind = "pass" if o["exact_match"] else "mismatch"
        d = disposition(r)
        out.append({
            "old_id": r["id"], "new_id": r["id"], "old_split": m["split"], "source_id": m["source_id"],
            "old_text_wrong_sha256": m["text_wrong_sha256"], "old_text_correct_sha256": m["text_correct_sha256"],
            "old_status": m["audit_status"], "old_blind": oldblind,
            "new_state": r["state"], "new_disposition": d,
            "new_text_wrong_sha256": m["text_wrong_sha256"], "new_text_correct_sha256": m["text_correct_sha256"],
            "text_changed": False,
            "change_reason": ("原样保留：第一轮盲答 %s，第二轮字段判定有效" % ("一致" if r["exact_match"] else "不一致但参考唯一")) if r["state"] == "accept_asis"
                             else ("重新注错：%s" % ("专名越界 protected_true" if r["protected_true"] else r["reason"])) if d == "重新注错"
                             else ("换原句：%s" % r["reason"]) if d == "换原句"
                             else ("待定：%s" % r["reason"]) if d == "待定"
                             else ("淘汰：%s" % r["reason"]),
        })
    with open(HERE / "17_disposition.jsonl", "w", encoding="utf-8") as f:
        for x in out: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(HERE / "17_disposition.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)

    # 统计
    disp = Counter(x["new_disposition"] for x in out)
    oldst = Counter(x["old_status"] for x in out)
    cross = Counter((x["old_status"], x["new_disposition"]) for x in out)
    oldmis = [x for x in out if x["old_status"] == "ai_blind_fail_alternate_answer"]
    oldpass = [x for x in out if x["old_status"] == "ai_blind_pass"]
    summary = {
        "n": len(out), "disposition": dict(disp), "old_status": dict(oldst),
        "old_status_x_new_disposition": {f"{k[0]}|{k[1]}": v for k, v in cross.items()},
        "old_148": {"n": len(oldmis), "by_disposition": dict(Counter(x["new_disposition"] for x in oldmis))},
        "old_352": {"n": len(oldpass), "by_disposition": dict(Counter(x["new_disposition"] for x in oldpass)),
                     "problems": sum(1 for x in oldpass if x["new_disposition"] != "原样保留")},
        "old_500_unsampled": {"n": 500, "by_disposition": dict(Counter(x["new_disposition"] for x in out if x["old_status"] == "not_blind_sampled_program_only"))},
        "new_text_changed": 0,
    }
    (HERE / "17_disposition_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["disposition"], ensure_ascii=False))
    print(json.dumps(summary["old_148"], ensure_ascii=False))
    print(json.dumps(summary["old_352"], ensure_ascii=False))


if __name__ == "__main__":
    main()
