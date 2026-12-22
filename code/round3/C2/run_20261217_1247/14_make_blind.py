# -*- coding: utf-8 -*-
"""Create fixed-seed stratified blind-review input (only blind id + text_wrong; no answers)."""
import json, hashlib, random, collections
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROWS = {}
for sp in ["train", "validation", "holdout"]:
    for l in (RUN / "11_release" / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l); ROWS[r["id"]] = r
meta = {m["id"]: m for m in [json.loads(x) for x in (RUN / "11_release" / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]}

seed = 20261218
rnd = random.Random(seed)
allids = list(ROWS)
# stratified by (source_id, correct?) with proportional allocation 500/1000
strata = collections.defaultdict(list)
for i in allids:
    m = meta[i]; tag = m["source_id"] + ("|correct" if m["event_count"] == 0 else "|wrong")
    strata[tag].append(i)
target = {}
for k, v in strata.items(): target[k] = round(500 * len(v) / 1000)
diff = 500 - sum(target.values())
for k in sorted(strata, key=lambda x: -len(strata[x])):
    if diff == 0: break
    if diff > 0: target[k] += 1; diff -= 1
    elif target[k] > 0: target[k] -= 1; diff += 1
picked = []
for k, v in strata.items():
    vv = sorted(v, key=lambda i: hashlib.sha256((str(seed) + i).encode()).hexdigest())
    picked += vv[:target[k]]
rnd.shuffle(picked)
assert len(picked) == 500, len(picked)
out = RUN / "14_blind_review"
out.mkdir(exist_ok=True)
with open(out / "blind_input.jsonl", "w", encoding="utf-8") as f:
    for i, pid in enumerate(picked, 1):
        f.write(json.dumps({"blind_id": f"B{i:04d}", "text_wrong": ROWS[pid]["text_wrong"]}, ensure_ascii=False) + "\n")
key = {f"B{i:04d}": pid for i, pid in enumerate(picked, 1)}
(out / "blind_key.json").write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
h = hashlib.sha256((out / "blind_input.jsonl").read_bytes()).hexdigest()
(out / "blind_input.sha256.txt").write_text(h + "\n", encoding="utf-8")
# coverage report
cov = collections.Counter()
for pid in picked:
    m = meta[pid]; cov["correct"] += (m["event_count"] == 0)
    cov["wrong"] += (m["event_count"] > 0)
    cov["len>=65"] += (m["len"] >= 65)
    cov["runs4"] += (m["run_count"] == 4)
    cov["mixed2+"] += (m["type_count"] >= 2)
    for e in m["events"]: cov["type_" + e["type"]] += 1
print("picked", len(picked), "hash", h)
print("coverage", dict(cov))
print("sources", collections.Counter(meta[i]["source_id"] for i in picked))
print("genres", collections.Counter(meta[i]["genre"] for i in picked))
print("domains", collections.Counter(meta[i]["domain"] for i in picked))
