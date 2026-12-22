# -*- coding: utf-8 -*-
"""Choose one concrete combo per wrong sentence to approximate six-type event quotas."""
import json, random, collections, hashlib
from pathlib import Path

RUN = Path(__file__).resolve().parent
plan = json.loads((RUN / "10_event_plan_feature.json").read_text(encoding="utf-8"))
bagj = json.loads((RUN / "09_combo_bags.json").read_text(encoding="utf-8"))
pool = [json.loads(x) for x in (RUN / "05_candidate_pool_clean.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
for i, c in enumerate(pool): c["uid"] = i
uid2c = {c["uid"]: c for c in pool}
TYPES = ["homophone", "near", "shape", "ime", "word", "initial"]
TARGET = {"homophone": .20, "near": .15, "shape": .20, "ime": .25, "word": .15, "initial": .05}

feat = {int(k): tuple(v) for k, v in plan["feature"].items()}
correct = {sp: set(v) for sp, v in plan["correct"].items()}
wrong = list(feat)

# options for each wrong seq: list of tuple(uid) -> types tuple
opts = {}
for s in wrong:
    fk = f"{feat[s][0]}_{feat[s][1]}"
    combos = bagj[str(s)][fk]
    lst = []
    seen = set()
    for co in combos:
        tg = tuple(uid2c[u]["type"] for u in co)
        sig = (tg, len(co))
        if sig in seen: continue
        seen.add(sig)
        lst.append((co, tg))
    opts[s] = lst

# total events feasibility
print("options per seq avg", sum(map(len, opts.values())) / len(opts))
allt = collections.Counter()
for s in wrong:
    for co, tg in opts[s]: allt.update(tg)
print("types over all options", allt)

# start: random option
rng = random.Random(20261219)
choice = {}
counts = collections.Counter(); total = 0
for s in wrong:
    i = rng.randrange(len(opts[s])); choice[s] = i
    for t in opts[s][i][1]: counts[t] += 1
    total += len(opts[s][i][1])
print("start", counts, total)


def cost(cnt, tot, top10share=0):
    c = sum(((cnt[t] / max(1, tot)) - TARGET[t]) ** 2 for t in TYPES)
    return c * 10000 + top10share * 2


best = cost(counts, total); print("start cost", best)
for it in range(30):
    changed = 0
    order = list(wrong); rng.shuffle(order)
    for s in order:
        cur = choice[s]; curtg = opts[s][cur][1]
        for j, (co, tg) in enumerate(opts[s]):
            if j == cur: continue
            for t in curtg: counts[t] -= 1
            for t in tg: counts[t] += 1
            nt = total - len(curtg) + len(tg)
            cc = cost(counts, nt)
            if cc < best:
                best = cc; choice[s] = j; cur = j; curtg = tg; total = nt
            else:
                for t in curtg: counts[t] += 1
                for t in tg: counts[t] -= 1
        if choice[s] != cur: changed += 1
    print(it, round(best, 3), total, {t: round(counts[t] / total * 100, 1) for t in TYPES})
    if not changed: break

# save
out = {"choice": {str(s): list(opts[s][choice[s]][0]) for s in wrong}, "correct": plan["correct"]}
(RUN / "10_event_plan_combos.json").write_text(json.dumps(out), encoding="utf-8")
print("final counts", counts, "total", total)
print("pct", {t: round(counts[t] / total * 100, 1) for t in TYPES})
print("eventcount dist", collections.Counter(len(opts[s][choice[s]][1]) for s in wrong))
