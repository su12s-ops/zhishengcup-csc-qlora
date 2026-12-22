# -*- coding: utf-8 -*-
"""29_rejected_candidate_review: 对六类被拒候选固定随机抽样≥10条（不足全看），检查是否误杀自然候选。"""
import collections
import importlib.util
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"
sys.path.insert(0, str(ROOT / "round3" / "C" / "packages"))


def main():
    spec = importlib.util.spec_from_file_location("g21", HERE / "05_generators.py")
    G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
    spec2 = importlib.util.spec_from_file_location("p21", HERE / "06_protection.py")
    P = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(P)

    meta = [json.loads(x) for x in (C2 / "11_release/metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    idtext = {}
    for s in ["train", "validation", "holdout"]:
        for line in (C2 / f"11_release/{s}.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line); idtext[x["id"]] = x["text_correct"]
    texts = [idtext[m["id"]] for m in meta[:120]]  # 足够收集每类 ≥10 被拒
    rej = collections.defaultdict(list)
    seen = set()
    for t in texts:
        sp = P.detect(t)
        for c in G.generate_all(t):
            ok, why = G.accept_candidate(t, c, sp)
            if not ok:
                key = (c["type"], c["start"], c["end"], c["correct"], c["wrong"])
                if key not in seen:
                    seen.add(key); rej[c["type"]].append({"text": t, "candidate": c, "reason": why})
    rng = random.Random(20261220)
    out = {}
    for t, arr in rej.items():
        pick = arr if len(arr) <= 10 else rng.sample(arr, 10)
        out[t] = {"total_rejected_in_sample": len(arr), "sampled": len(pick), "items": pick}
    (HERE / "29_rejected_candidate_sample.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (v["total_rejected_in_sample"], v["sampled"]) for k, v in out.items()}, ensure_ascii=False))
    for t, v in out.items():
        print("==", t)
        for it in v["items"][:3]:
            print("  ", it["reason"], "|", it["candidate"]["correct"], "->", it["candidate"]["wrong"], "|", it["text"][:50])


if __name__ == "__main__":
    main()
