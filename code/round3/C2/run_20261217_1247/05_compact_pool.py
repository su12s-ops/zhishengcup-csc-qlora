# -*- coding: utf-8 -*-
"""Stream the big accepted-candidate pool and keep top-N per (sentence, type) by hashed rank."""
import json, hashlib, heapq, collections
from pathlib import Path

RUN = Path(__file__).resolve().parent
SRC = RUN / "05_candidate_pool.jsonl"
DST = RUN / "05_candidate_pool_small.jsonl"
N = 14
heap = collections.defaultdict(list)  # key -> heap of (negscore, uid, line)

with open(SRC, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip(): continue
        c = json.loads(line)
        key = (c["seq"], c["type"])
        sc = int(hashlib.sha256(("compact" + c["rule_id"] + str(c["start"])).encode()).hexdigest()[:12], 16)
        item = (sc, c["rule_id"] + "@" + str(c["start"]), line)
        h = heap[key]
        if len(h) < N: heapq.heappush(h, item)
        elif sc > h[0][0]: heapq.heapreplace(h, item)

out = []
for key, h in heap.items():
    for sc, uid, line in h: out.append(line.strip())
DST.write_text("\n".join(out) + "\n", encoding="utf-8")
print("groups", len(heap), "kept", len(out), "bytes", DST.stat().st_size)
print("bytype", collections.Counter(json.loads(x)["type"] for x in out))
print("sent_cover", {t: len({json.loads(x)["seq"] for x in out if json.loads(x)["type"] == t}) for t in ["homophone", "near", "shape", "ime", "word", "initial"]})
