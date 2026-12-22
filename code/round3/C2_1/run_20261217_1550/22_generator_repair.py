# -*- coding: utf-8 -*-
"""22_generator_repair: 六类生成器修复核验（word / initial 两个短板 + 候选漏斗真实计数）。

对比：C2 05_candidate_scan.json（修前） vs C2.1 重扫（修后）。
"""
import collections
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"
sys.path.insert(0, str(ROOT / "round3" / "C" / "packages"))


def main():
    spec = importlib.util.spec_from_file_location("g21", HERE / "05_generators.py")
    G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
    meta = [json.loads(x) for x in (C2 / "11_release/metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = {}
    for s in ["train", "validation", "holdout"]:
        for line in (C2 / f"11_release/{s}.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line); rows[x["id"]] = x
    texts = [rows[m["id"]]["text_correct"] for m in meta]

    scan = json.loads((C2 / "05_candidate_scan.json").read_text(encoding="utf-8"))
    before_final = collections.Counter(e["type"] for m in meta for e in m["events"])

    # --- initial: 修后重扫（刚才的 05_generators.py 已含 word key fix） ---
    sub = collections.Counter()
    for t in texts:
        for c in G.gen_initial(t):
            sub[c["evidence"].get("subtype", "?")] += 1
    init_before = collections.Counter(e.get("evidence", {}).get("subtype", "?") for m in meta for e in m["events"] if e["type"] == "initial")

    # --- word: 新的自建语境词表 ---
    wc = [json.loads(x) for x in (HERE / "05_generators_data/word_context_c21.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    cands = [json.loads(x) for x in (C2 / "03_collection/candidates_all.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    alltexts = texts + [c["text"] for c in cands]

    wh = collections.Counter()
    for t in alltexts:
        for r in wc:
            for mm in re.finditer(re.escape(r["correct"]), t):
                st = mm.start(); win = t[max(0, st - 4):st + len(r["correct"]) + 6]
                if not r.get("accept") or re.search(r["accept"], win):
                    wh[r["id"]] += 1
    in1000 = 0; inall = 0
    for t in texts:
        for r in wc:
            if r["correct"] in t and re.search(r["accept"] or ".*", t): in1000 += 1; break
    for t in alltexts:
        for r in wc:
            if r["correct"] in t and re.search(r["accept"] or ".*", t): inall += 1; break

    out = {
        "before": {"final_by_type": dict(before_final), "initial_subtypes": dict(init_before),
                   "word_candidates": scan["word"]["raw"], "word_accepted": scan["word"]["accepted"]},
        "after_initial_scan": {"subtype_counts": dict(sub),
                               "note": "05_generators.py 的 word key bug 在 C2 盲审后已修；C2 候选池是修前生成，subtype 全为 single。修复后重扫 1000 句可得 word 简拼候选。"},
        "after_word_context_table": {"n_pairs": len(wc), "sentence_hits_1000": in1000, "sentence_hits_all_candidates": inall,
                                     "per_pair_hits_all": dict(wh.most_common(20))},
        "word_root_cause": {
            "explain": "C2 的 confusion_pairs 187 条中仅 30 个 correct 词在 1000 句出现；accept 语境过滤后 66 候选；最终组合只选 13 事件。",
            "pairs_with_occurrence": 30, "candidate_pool_word": 66, "final_word_events": before_final.get("word", 0),
            "final_word_pct": round(100 * before_final.get("word", 0) / sum(before_final.values()), 2),
        },
    }
    (HERE / "22_generator_repair.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
