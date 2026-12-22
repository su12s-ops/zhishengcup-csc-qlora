# -*- coding: utf-8 -*-
"""After adding C1 word rules: regenerate word-type candidates over the 1000 and merge into small pool."""
import json, sys, importlib.util
from pathlib import Path
RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
spec = importlib.util.spec_from_file_location("G", RUN / "05_generators.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
spec2 = importlib.util.spec_from_file_location("P", RUN / "06_protection.py"); P = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(P)
rows = [json.loads(x) for x in (RUN / "07_selected_1000.jsonl").read_text(encoding="utf-8").splitlines()]
small = RUN / "05_candidate_pool_small.jsonl"
have = set()
for l in small.read_text(encoding="utf-8").splitlines():
    if l.strip():
        c = json.loads(l); have.add((c["seq"], c["type"], c["start"], c["end"], c["correct"], c["wrong"]))
new = []
for r in rows:
    prots = P.detect(r["text"])
    for c in G.gen_word(r["text"]):
        ok, why = G.accept_candidate(r["text"], c, prots)
        if not ok: continue
        k = (r["seq"], c["type"], c["start"], c["end"], c["correct"], c["wrong"])
        if k in have: continue
        have.add(k)
        c2 = dict(c); c2["cid"] = r["cid"]; c2["seq"] = r["seq"]
        new.append(c2)
with open(small, "a", encoding="utf-8") as f:
    for c in new: f.write(json.dumps(c, ensure_ascii=False) + "\n")
print("added word", len(new), "total", sum(1 for _ in open(small, encoding="utf-8")))
import collections
print(collections.Counter(json.loads(l)["type"] for l in open(small, encoding="utf-8")))
