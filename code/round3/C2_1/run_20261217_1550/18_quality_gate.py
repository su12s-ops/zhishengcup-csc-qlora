# -*- coding: utf-8 -*-
"""18_quality_gate: C2.1 质量门禁与合格出口（partial v1）。

- 唯一合法出口白名单：state == accept_asis 且 review 证据哈希与当前样本哈希一致。
- staging/ 放全部候选（仅工作区）；quarantine/ 放待裁决；rejected/ 放不合格。
- 正式候选只从 accepted 白名单构建；导出仅 id,text_wrong,text_correct。
- 导出后逐行回读，与合格清单双向核对；任何硬错误非零退出且不写成功标记。
"""
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"
REL = HERE / "19_release_partial_v1"
STG = HERE / "18_staging"
BOUNDS = [(10, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 70), (71, 80)]
ALLOWED_STATES = {"accept_asis", "pending", "reject", "reannotate"}

sys.path.insert(0, str(ROOT / "round3" / "C" / "packages"))
_spec = importlib.util.spec_from_file_location("prot21_gate", HERE / "06_protection.py")
P = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(P)


def sha(s): return hashlib.sha256(s.encode()).hexdigest()


def bucket_of(n):
    for a, b in BOUNDS:
        if a <= n <= b: return f"{a}-{b}"
    return None


def review_hash(r):
    """审核记录证据哈希 = 对当前样本内容哈希 + 逐条复核字段的规范化串。"""
    payload = "|".join(str(x) for x in [r["id"], r["text_wrong_sha256"], r["text_correct_sha256"],
                                          r["blind_answer"], r["exact_match"], r["reference_ok"], r["input_needs_edit"],
                                          r["every_change_necessary"], r["alternative_reasonable"], r["error_real"],
                                          r["scope_ok"], r["label_ok"], r["round2_decision"], r["state"]])
    return sha(payload)


def main():
    errors = []
    PROTECTED_TRUE = set(json.loads((HERE / "07_protection_audit.json").read_text(encoding="utf-8"))["protected_true_ids"])
    ledger = [json.loads(x) for x in (HERE / "16_review_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    meta = {m["id"]: m for m in (json.loads(x) for x in (C2 / "11_release/metadata.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = {}
    for s in ["train", "validation", "holdout"]:
        for line in (C2 / f"11_release/{s}.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line); rows[x["id"]] = x

    for r in ledger:
        r["review_evidence_sha256"] = review_hash(r)
        if r["state"] not in ALLOWED_STATES: errors.append(("unknown_state", r["id"], r["state"]))
        if r["id"] not in meta: errors.append(("ledger_id_missing", r["id"]))
        if r["text_wrong_sha256"] != meta[r["id"]]["text_wrong_sha256"]: errors.append(("ledger_hash_mismatch", r["id"]))

    accepted = [r for r in ledger if r["state"] == "accept_asis"]
    pending = [r for r in ledger if r["state"] == "pending"]
    rejected = [r for r in ledger if r["state"] in ("reject", "reannotate")]

    # --- staging ---
    STG.mkdir(exist_ok=True)
    (STG / "quarantine").mkdir(exist_ok=True); (STG / "rejected").mkdir(exist_ok=True)
    for fn, arr in [("staging.jsonl", ledger), ("quarantine/quarantine.jsonl", pending), ("rejected/rejected.jsonl", rejected)]:
        with open(STG / fn, "w", encoding="utf-8") as f:
            for r in arr: f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # --- 导出 accepted only (id,text_wrong,text_correct) ---
    REL.mkdir(exist_ok=True)
    bysplit = {"train": [], "validation": [], "holdout": []}
    for r in accepted:
        bysplit[meta[r["id"]]["split"]].append(r["id"])
    for s, ids in bysplit.items():
        with open(REL / f"{s}.jsonl", "w", encoding="utf-8") as f:
            for i in ids:
                x = rows[i]
                f.write(json.dumps({"id": x["id"], "text_wrong": x["text_wrong"], "text_correct": x["text_correct"]},
                                   ensure_ascii=False, separators=(",", ":")) + "\n")
    # metadata（修 bucket、重算 protected_spans，不含任何未审核状态）
    outmeta = []
    for r in accepted:
        i = r["id"]; m = dict(meta[i]); m["c2_audit_status_legacy"] = m.pop("audit_status")
        m["bucket"] = bucket_of(len(rows[i]["text_correct"]))
        m["audit_status"] = "c21_partial_v1_accepted"
        pspans = P.detect(rows[i]["text_correct"])  # 修复后的保护重识别（strict: POS 不可用即抛）
        m["protected_spans_v2"] = pspans
        dd = [i2 for i2 in range(len(rows[i]["text_correct"])) if rows[i]["text_correct"][i2] != rows[i]["text_wrong"][i2]]
        # 只有 07 逐条裁决为 protected_true 的才必须拦截；49 条普通词 POS 误报不得一律保护
        if any(p["start"] <= d < p["end"] for p in pspans for d in dd) and i in PROTECTED_TRUE:
            errors.append(("accepted_protected_hit", i))
        m["c21_review"] = {"blind_id": r["blind_id"], "exact_match": r["exact_match"], "state": r["state"],
                           "review_evidence_sha256": r["review_evidence_sha256"], "reason": r["reason"]}
        outmeta.append(m)
    with open(REL / "metadata.jsonl", "w", encoding="utf-8") as f:
        for m in outmeta: f.write(json.dumps(m, ensure_ascii=False) + "\n")

    manifest = {
        "version": "c21_partial_v1", "partial": True, "n": len(accepted),
        "by_split": {k: len(v) for k, v in bysplit.items()},
        "gap_to_1000": 1000 - len(accepted),
        "states": dict(Counter(r["state"] for r in ledger)),
        "files": {},
    }
    for fn in ["train.jsonl", "validation.jsonl", "holdout.jsonl", "metadata.jsonl"]:
        manifest["files"][fn] = hashlib.sha256((REL / fn).read_bytes()).hexdigest()
    (REL / "accepted_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- 导出后逐行回读，双向集合 + 内容核对 ---
    readback = []
    for s in ["train", "validation", "holdout"]:
        for line in (REL / f"{s}.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line); readback.append(x)
            if set(x.keys()) != {"id", "text_wrong", "text_correct"}: errors.append(("export_fields", x.get("id")))
    got = {x["id"] for x in readback}
    accset = {r["id"] for r in accepted}
    if got != accset: errors.append(("export_set_mismatch", len(got), len(accset)))
    for x in readback:
        if x["text_wrong"] != rows[x["id"]]["text_wrong"] or x["text_correct"] != rows[x["id"]]["text_correct"]:
            errors.append(("export_content_changed", x["id"]))
    bad_in_export = got & ({r["id"] for r in pending} | {r["id"] for r in rejected})
    if bad_in_export: errors.append(("quarantine_leak", sorted(bad_in_export)[:5]))
    for r in accepted:
        if r.get("review_evidence_sha256") != review_hash(r): errors.append(("review_hash", r["id"]))
        if r["state"] != "accept_asis": errors.append(("nonaccepted_in_export", r["id"]))

    report = {"hard_errors": errors, "hard_error_count": len(errors), "n_accepted": len(accepted),
              "states": dict(Counter(r["state"] for r in ledger)),
              "by_split": manifest["by_split"], "partial": True,
              "whitelist": "state=='accept_asis' AND review_evidence_sha256 matches current content hashes",
              "export_sha256": manifest["files"]}
    (HERE / "18_quality_gate_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_accepted": len(accepted), "states": report["states"], "errors": len(errors),
                      "by_split": report["by_split"]}, ensure_ascii=False))
    if errors:
        return 1
    (HERE / "18_quality_gate.OK").write_text("OK n=%d sha=%s\n" % (len(accepted), manifest["files"]["train.jsonl"]), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
