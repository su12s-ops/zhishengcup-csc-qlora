# -*- coding: utf-8 -*-
"""Scan six generators over the selected 1,000 correct sentences; apply independent acceptance."""
import json
import sys
import collections
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import importlib
G = importlib.import_module("05_generators")
P = importlib.import_module("06_protection")


def main():
    rows = [json.loads(x) for x in (HERE / "07_selected_1000.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    pool = []
    stats = collections.defaultdict(lambda: {"raw": 0, "accepted": 0, "reject": collections.Counter()})
    examples_acc = collections.defaultdict(list)
    examples_rej = collections.defaultdict(list)
    for rec in rows:
        text = rec["text"]
        try:
            prots = P.detect(text)
        except Exception:
            prots = []
        cands = G.generate_all(text)
        for c in cands:
            t = c["type"]; stats[t]["raw"] += 1
            ok, why = G.accept_candidate(text, c, prots)
            if ok:
                stats[t]["accepted"] += 1
                c2 = dict(c, cid=rec["cid"], seq=rec["seq"])
                pool.append(c2)
                if len(examples_acc[t]) < 10: examples_acc[t].append({"text": text, "candidate": c})
            else:
                stats[t]["reject"][why] += 1
                if len(examples_rej[t]) < 5: examples_rej[t].append({"text": text, "candidate": c, "reason": why})
    out = {t: {"raw": v["raw"], "accepted": v["accepted"], "reject": dict(v["reject"]),
               "pass_rate": round(v["accepted"] / max(1, v["raw"]), 4),
               "distinct_rules": len({c["rule_id"] for c in pool if c["type"] == t})} for t, v in stats.items()}
    (HERE / "05_candidate_scan.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(HERE / "05_candidate_pool.jsonl", "w", encoding="utf-8") as f:
        for c in pool: f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(HERE / "05_generator_examples.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": examples_acc, "rejected": examples_rej}, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
