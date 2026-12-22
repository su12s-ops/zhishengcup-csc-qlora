# -*- coding: utf-8 -*-
"""Rebuild near-type candidates after fixing generator index (previously used two-step NEAR map)."""
import json, sys, importlib.util, hashlib, collections
from pathlib import Path

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
spec = importlib.util.spec_from_file_location("G", RUN / "05_generators.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
spec2 = importlib.util.spec_from_file_location("P", RUN / "06_protection.py"); P = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(P)

rows = [json.loads(x) for x in (RUN / "07_selected_1000.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
small = RUN / "05_candidate_pool_small.jsonl"
old = [json.loads(x) for x in small.read_text(encoding="utf-8").splitlines() if x.strip()]
# backup once
bkp = RUN / "05_candidate_pool_small_v1_nearbug.jsonl"
if not bkp.exists(): bkp.write_text(small.read_text(encoding="utf-8"), encoding="utf-8")

non_near = [c for c in old if c["type"] != "near"]
# recompute near candidates
buck = collections.defaultdict(list)
for r in rows:
    t = r["text"]; prots = P.detect(t)
    for c in G.gen_near(t):
        ok, why = G.accept_candidate(t, c, prots)
        if not ok: continue
        c = dict(c); c["cid"] = r["cid"]; c["seq"] = r["seq"]
        sc = int(hashlib.sha256(("compact" + c["rule_id"] + str(c["start"])).encode()).hexdigest()[:12], 16)
        buck[r["seq"]].append((sc, c))
new_near = []
for seq, ls in buck.items():
    ls.sort(key=lambda x: -x[0])
    new_near += [c for _, c in ls[:14]]
newpool = non_near + new_near
with open(small, "w", encoding="utf-8") as f:
    for c in newpool: f.write(json.dumps(c, ensure_ascii=False) + "\n")
print("old", len(old), "nonnear", len(non_near), "new near", len(new_near), "total", len(newpool), "seq with near", len(buck))
print(collections.Counter(c["type"] for c in newpool))
