# -*- coding: utf-8 -*-
"""04_baseline_recheck: 用当前磁盘实物重算 C2 独立审核的七条待核线索（只读 C2）。

输出: 04_baseline_recheck.json
"""
import collections
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"


def load(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    meta = load(C2 / "11_release/metadata.jsonl")
    rows = {s: load(C2 / f"11_release/{s}.jsonl") for s in ["train", "validation", "holdout"]}
    byid = {r["id"]: r for rs in rows.values() for r in rs}
    out = {}

    # --- 1) 1000 / 800-100-100, 840 wrong 160 correct, unique originals, ids ---
    out["counts"] = {
        "total": len(meta), "splits": {s: len(rows[s]) for s in rows},
        "wrong_rows": sum(1 for r in byid.values() if r["text_wrong"] != r["text_correct"]),
        "correct_rows": sum(1 for r in byid.values() if r["text_wrong"] == r["text_correct"]),
        "unique_correct": len({r["text_correct"] for r in byid.values()}),
        "unique_wrong": len({r["text_wrong"] for r in byid.values()}),
        "ids_consistent": set(byid) == {m["id"] for m in meta},
        "per_split_wrong_correct": {s: [sum(1 for r in rows[s] if r["text_wrong"] != r["text_correct"]),
                                         sum(1 for r in rows[s] if r["text_wrong"] == r["text_correct"])] for s in rows},
    }

    # --- 2) sources ---
    src = collections.Counter(m["source_id"] for m in meta)
    wikimedia = {"wikipedia", "wikibooks", "wikinews", "wikivoyage", "wikiversity"}
    sysc = collections.Counter()
    for m in meta:
        s = m["source_id"]
        if s in wikimedia: sysc["Wikimedia五计划"] += 1
        elif s in ("python_docs", "mdn"): sysc["Python+MDN"] += 1
        elif s == "who": sysc["WHO"] += 1
        elif s == "gongbao": sysc["中国政府系统"] += 1
        else: sysc[s] += 1
    out["sources"] = {
        "by_source": dict(src.most_common()),
        "max_source": max(src.items(), key=lambda kv: kv[1]),
        "max_source_pct": round(100 * max(src.values()) / len(meta), 2),
        "gongbao_pct": round(100 * src.get("gongbao", 0) / len(meta), 2),
        "by_system": dict(sysc),
        "system_shares": {k: round(100 * v / len(meta), 1) for k, v in sysc.items()},
        "doc_count": len({m["doc_id"] for m in meta}),
        "top_doc": collections.Counter(m["doc_id"] for m in meta).most_common(1)[0],
        "domain": dict(collections.Counter(m.get("domain") for m in meta).most_common()),
        "genre": dict(collections.Counter(m.get("genre") for m in meta).most_common()),
    }

    # --- 3) blind review 500 ---
    raw = load(C2 / "14_blind_review/blind_review_raw.jsonl")
    finals = load(C2 / "14_blind_review/blind_review_final.jsonl")
    qids = json.loads((C2 / "15_quarantine_ids.json").read_text(encoding="utf-8"))
    mis = [r for r in raw if not r["exact_match"]]
    out["blind"] = {
        "n": len(raw), "exact_match": sum(1 for r in raw if r["exact_match"]),
        "accuracy": round(sum(1 for r in raw if r["exact_match"]) / len(raw), 4),
        "mismatch": len(mis),
        "len_mismatch": sum(1 for r in raw if not r["len_equal"]),
        "mismatch_by_split": dict(collections.Counter(r["split"] for r in mis)),
        "final_status": dict(collections.Counter(x.get("verdict") for x in finals)),
        "quarantine_n": qids.get("n"), "quarantine_ids_n": len(qids.get("ids", [])),
        "quarantine_still_exported": {s: sum(1 for r in rows[s] if r["id"] in set(qids["ids"])) for s in rows},
        "meta_audit_status": dict(collections.Counter(m["audit_status"] for m in meta)),
    }

    # --- 4) event counts ---
    ev = [e for m in meta for e in m["events"]]
    out["events"] = {
        "total": len(ev), "by_type": dict(collections.Counter(e["type"] for e in ev)),
        "word": sum(1 for e in ev if e["type"] == "word"),
        "initial": sum(1 for e in ev if e["type"] == "initial"),
        "initial_subtypes": dict(collections.Counter(e.get("evidence", {}).get("subtype", "?") for e in ev if e["type"] == "initial")),
        "event_count_dist": dict(collections.Counter(m["event_count"] for m in meta)),
    }

    # --- 5) bucket ---
    BOUNDS = [(10, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 70), (71, 80)]
    actual = collections.Counter()
    mismatch = 0
    for m in meta:
        n = len(byid[m["id"]]["text_correct"])
        exp = next(f"{a}-{b}" for a, b in BOUNDS if a <= n <= b)
        actual[exp] += 1
        if exp != m["bucket"]: mismatch += 1
    out["bucket"] = {
        "actual_by_len": dict(actual), "metadata_bucket_dist": dict(collections.Counter(m["bucket"] for m in meta)),
        "mismatch": mismatch, "example": next({"id": m["id"], "len": len(byid[m["id"]]["text_correct"]), "stored": m["bucket"]}
                                               for m in meta if m["bucket"] != next(f"{a}-{b}" for a, b in BOUNDS if a <= len(byid[m["id"]]["text_correct"]) <= b)),
    }

    # --- 6) unseen maps (old report claim 135/129) ---
    maps = {s: {(e["correct"], e["wrong"]) for m in meta if m["split"] == s for e in m["events"]} for s in rows}
    out["unseen_maps_old_claim"] = {s: len(maps[s] - maps["train"]) for s in ["validation", "holdout"]}
    # sentence-level count using old claim definition (sentence has >=1 event pair unseen)
    for s in ["validation", "holdout"]:
        ids = set()
        for m in meta:
            if m["split"] == s and any((e["correct"], e["wrong"]) not in maps["train"] for e in m["events"]): ids.add(m["id"])
        out.setdefault("unseen_sentences_old_claim", {})[s] = len(ids)

    # --- 7) hash / tests logs ---
    lines = (C2 / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    out["hashes"] = {"sha_list_lines": len(lines)}
    gtest = (C2 / "05_generators_test.out").read_text(encoding="utf-8", errors="ignore")
    out["generator_test_log_tail"] = gtest[-500:]
    out["files"] = {
        "SHA256SUMS": (C2 / "SHA256SUMS.txt").exists(),
        "12_verify_out": (C2 / "12_verify_release.out").read_text(encoding="utf-8", errors="ignore")[-300:],
        "13_duplicate_report": json.loads((C2 / "13_duplicate_report.json").read_text(encoding="utf-8")),
    }
    out["computed_at"] = "2026-12-17"
    (HERE / "04_baseline_recheck.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
