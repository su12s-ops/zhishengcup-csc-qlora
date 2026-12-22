# -*- coding: utf-8 -*-
"""Assign (diff_chars, runs) quotas to wrong sentences per split via max flow, then choose combos to fit six-type event quotas."""
import json, random, collections, hashlib
from pathlib import Path

RUN = Path(__file__).resolve().parent
rows = [json.loads(x) for x in (RUN / "08_selected_with_split.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
bags = json.loads((RUN / "09_combo_bags.json").read_text(encoding="utf-8"))
pool = [json.loads(x) for x in (RUN / "05_candidate_pool_small.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
for i, c in enumerate(pool): c["uid"] = i
uid2c = {c["uid"]: c for c in pool}

WRONG = {"train": 680, "validation": 80, "holdout": 80}
CORRECT = {"train": 120, "validation": 20, "holdout": 20}

# demand (d,r) per split
DM = {
 "train": {(2,1):121,(2,2):157,(3,1):49,(3,2):81,(3,3):109,(4,3):95,(4,4):68},
 "validation": {(2,1):14,(2,2):19,(3,1):6,(3,2):10,(3,3):12,(4,3):11,(4,4):8},
}
DM["holdout"] = dict(DM["validation"])


class Dinic:
    def __init__(self, n): self.n = n; self.g = [[] for _ in range(n)]
    def add(self, u, v, c):
        self.g[u].append([v, c, len(self.g[v])]); self.g[v].append([u, 0, len(self.g[u]) - 1])
    def flow(self, s, t):
        res = 0
        while True:
            lev = [-1] * self.n; lev[s] = 0; q = [s]
            for u in q:
                for v, c, _ in self.g[u]:
                    if c > 0 and lev[v] < 0: lev[v] = lev[u] + 1; q.append(v)
            if lev[t] < 0: break
            it = [0] * self.n
            def dfs(u, f):
                if u == t: return f
                while it[u] < len(self.g[u]):
                    e = self.g[u][it[u]]
                    if e[1] > 0 and lev[e[0]] == lev[u] + 1:
                        got = dfs(e[0], min(f, e[1]))
                        if got: e[1] -= got; self.g[e[0]][e[2]][1] += got; return got
                    it[u] += 1
                return 0
            while True:
                f = dfs(s, 10 ** 6)
                if not f: break
                res += f
        return res


def flow_split(split, eligible_seqs):
    demand = DM[split]
    fkeys = sorted(demand)
    seqs = list(eligible_seqs)
    nS = len(seqs); nF = len(fkeys)
    S = 0; base = 1; F0 = 1 + nS; T = F0 + nF; N = T + 1
    d = Dinic(N)
    for i, s in enumerate(seqs): d.add(S, base + i, 1)
    for i, s in enumerate(seqs):
        ks = set(bags[str(s)].keys())
        for j, fk in enumerate(fkeys):
            if f"{fk[0]}_{fk[1]}" in ks: d.add(base + i, F0 + j, 1)
    for j, fk in enumerate(fkeys): d.add(F0 + j, T, demand[fk])
    v = d.flow(S, T)
    # derive assignment: inspect the seq->feature edges flow (reverse capacity)
    assign = {}
    for i, s in enumerate(seqs):
        for j, fk in enumerate(fkeys):
            for e in d.g[base + i]:
                if e[0] == F0 + j and e[1] == 0:  # used
                    assign[s] = fk; break
    return v, assign


def main():
    rng = random.Random(20261218)
    # trap: sentences containing correct use of easy-to-confuse words
    trap_words = ["必须", "权利", "权力", "反映", "反应", "度过", "渡过", "作为", "进一步", "报道", "沟通",
                  "好像", "树立", "辐射", "陷阱", "竣工", "坐落", "具有", "重要", "需要", "应该", "启示"]
    correct = {}
    for split in ["train", "validation", "holdout"]:
        ss = [r for r in rows if r["split"] == split]
        tr = [r["seq"] for r in ss if any(w in r["text"] for w in trap_words)]
        tr.sort(key=lambda s: hashlib.sha256(f"trap{ s }".encode()).hexdigest())
        pick = tr[:CORRECT[split]]
        other = [r["seq"] for r in ss if r["seq"] not in set(pick)]
        other.sort(key=lambda s: hashlib.sha256(f"fill{ s }".encode()).hexdigest())
        pick += other[:CORRECT[split] - len(pick)]
        correct[split] = pick
        print(split, "trap avail", len(tr), "picked correct", len(pick), "wrong", len(ss) - len(pick))

    assigns = {}
    for split in ["train", "validation", "holdout"]:
        wrong = [r["seq"] for r in rows if r["split"] == split and r["seq"] not in set(correct[split])]
        v, asg = flow_split(split, wrong)
        print(split, "flow", v, "need", WRONG[split], "assigned", len(asg))
        if v != WRONG[split]:
            print("INFEASIBLE", split); return
        assigns.update(asg)

    out = {"correct": correct, "feature": {str(k): list(v) for k, v in assigns.items()}}
    (RUN / "10_event_plan_feature.json").write_text(json.dumps(out), encoding="utf-8")
    print("saved feature assignment", len(assigns))
    print("feature counts", collections.Counter(assigns.values()))


if __name__ == "__main__":
    main()
