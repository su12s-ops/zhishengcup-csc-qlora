# -*- coding: utf-8 -*-
"""Quality filter for candidate pool: drop rare/garbled wrong chars before combo planning."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "C/packages"))
import jieba
jieba.initialize()
F = jieba.dt.FREQ

RUN = Path(__file__).resolve().parent
pool = [json.loads(x) for x in (RUN / "05_candidate_pool_small.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
TRAD = set()
for line in Path(__import__("opencc").__file__).parent.joinpath(r"dictionary\TSCharacters.txt").read_text(encoding="utf-8").splitlines():
    p = line.split("\t")
    if len(p) >= 2 and p[0] not in p[1]: TRAD.add(p[0])

out = []; rej = {}
for c in pool:
    t = c["type"]
    if t in ("homophone", "near", "shape") and min(F.get(ch, 0) for ch in c["wrong"]) < 500:
        rej[t] = rej.get(t, 0) + 1; continue
    if any(ch in TRAD for ch in c["wrong"]):
        rej["trad"] = rej.get("trad", 0) + 1; continue
    out.append(c)
(RUN / "05_candidate_pool_clean.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
print("kept", len(out), "of", len(pool), "rej", rej)
from collections import Counter
print(Counter(c["type"] for c in out))
