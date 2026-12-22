# -*- coding: utf-8 -*-
"""Enumerate feasible replacement combos for each selected sentence (for later flow planning)."""
import json, random, collections, itertools
from pathlib import Path

RUN = Path(__file__).resolve().parent
rows = [json.loads(x) for x in (RUN / "08_selected_with_split.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
pool = [json.loads(x) for x in (RUN / "05_candidate_pool_clean.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
for i, c in enumerate(pool): c["uid"] = i

by = collections.defaultdict(list)
for c in pool: by[c["seq"]].append(c)

# dedupe candidates by actual edit (same start/end/correct/wrong): keep first type; record alt_types
ded = {}
for i in range(1000):
    d = {}; alt = {}
    for c in by.get(i, []):
        k = (c["start"], c["end"], c["correct"], c["wrong"])
        if k not in d: d[k] = c
        else: alt.setdefault(id(d[k]), set()).add(c["type"])
    for k, c in d.items(): c["alt_types"] = sorted(alt.get(id(c), set()) - {c["type"]})
    ded[i] = list(d.values())

print("dedup", sum(len(ded[i]) for i in range(1000)))


def feat(text, combo):
    arr = list(text)
    for c in combo: arr[c["start"]:c["end"]] = c["wrong"]
    new = "".join(arr)
    ds = [i for i in range(len(text)) if new[i] != text[i]]
    if len(ds) < 2 or len(ds) > 4: return None
    s = set(ds); runs = sum(1 for i in ds if i - 1 not in s)
    return (len(ds), runs, len(combo), tuple(sorted(c["type"] for c in combo)))


def nonoverlap(combo):
    ss = sorted((c["start"], c["end"]) for c in combo)
    return all(ss[i][1] <= ss[i + 1][0] for i in range(len(ss) - 1))


def run():
    rng = random.Random(20261217)
    bags = {}
    for i, r in enumerate(rows):
        t = r["text"]; evs = ded[i]
        bag = collections.defaultdict(dict)  # (d,r) -> {typesig: combo}

        def add(combo):
            if not nonoverlap(combo): return
            f = feat(t, combo)
            if not f: return
            k = (f[0], f[1])
            sig = f[3]
            if sig not in bag[k] and len(bag[k]) < 80:
                bag[k][sig] = [c["uid"] for c in combo]

        for c in evs: add([c])
        n = len(evs)
        for a, b in itertools.combinations(range(n), 2): add([evs[a], evs[b]])
        # random 3/4 combos
        for _ in range(1200):
            k = rng.choice((3, 4))
            if n >= k:
                sel = rng.sample(evs, k)
                add(sel)
        bags[i] = bag
    # availability stats
    cov = collections.Counter()
    for i, b in bags.items():
        for k in b: cov[k] += 1
    print("features available (seq count):", sorted(cov.items()))
    print("total distinct seq-feature", sum(cov.values()))
    # save
    out = {}
    for i, b in bags.items():
        out[str(i)] = {str(k[0]) + "_" + str(k[1]): [[int(u) for u in combo] for combo in b[k].values()] for k in b}
    (RUN / "09_combo_bags.json").write_text(json.dumps(out), encoding="utf-8")
    print("saved", (RUN / "09_combo_bags.json").stat().st_size)


if __name__ == "__main__":
    run()
