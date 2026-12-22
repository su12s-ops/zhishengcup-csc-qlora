# -*- coding: utf-8 -*-
"""Select 1,000 independent correct sentences (800/100/100 splits later) with length/source quotas.

Uses max-flow to satisfy both margins exactly (transportation problem).
"""
import json, re, hashlib, random, collections
from pathlib import Path

RUN = Path(__file__).resolve().parent
CAND = RUN / "03_collection" / "candidates_all.jsonl"
OUT = RUN / "07_selected_1000.jsonl"
REC = RUN / "07_selection_report.json"

BUCKET_EDGES = [10, 21, 31, 41, 51, 61, 71, 81]
TARGET_BUCKETS = [20, 30, 100, 300, 350, 150, 50]  # 10-20,21-30,...,71-80
QUOTA = {"wikipedia": 160, "wikinews": 104, "wikibooks": 120, "wikivoyage": 90, "wikiversity": 50,
         "python_docs": 156, "mdn": 110, "who": 90, "gongbao": 120}

_TRAD = set()
for line in Path(__import__("opencc").__file__).parent.joinpath(r"dictionary\TSCharacters.txt").read_text(encoding="utf-8").splitlines():
    p = line.split("\t")
    if len(p) >= 2 and p[0] not in p[1]: _TRAD.add(p[0])

ARTICLE = re.compile(r"第[一二三四五六七八九十百千0-9]+条|第[一二三四五六七八九十百千0-9]+章|^{\s*[0-9]+\.|^[0-9]+[、.]")


def bucket_of(t):
    n = len(t)
    for i in range(7):
        if BUCKET_EDGES[i] <= n < BUCKET_EDGES[i + 1]: return i
    return -1


class Dinic:
    def __init__(self, n):
        self.n = n; self.g = [[] for _ in range(n)]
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
                    e = self.g[u][it[u]]; v, c, rev = e
                    if c > 0 and lev[v] == lev[u] + 1:
                        got = dfs(v, min(f, c))
                        if got: e[1] -= got; self.g[v][rev][1] += got; return got
                    it[u] += 1
                return 0
            while True:
                f = dfs(s, 10 ** 9)
                if not f: break
                res += f
        return res


def main():
    rows = [json.loads(x) for x in CAND.read_text(encoding="utf-8").splitlines() if x.strip()]
    keep = []; rej = collections.Counter()
    for r in rows:
        t = r["text"]
        if any(ch in _TRAD for ch in t): rej["trad"] += 1; continue
        if ARTICLE.search(t): rej["article"] += 1; continue
        b = bucket_of(t)
        if b < 0: rej["bucket"] += 1; continue
        r["bucket"] = b
        keep.append(r)
    print("kept", len(keep), "rej", rej)
    cap = [[0] * 7 for _ in QUOTA]
    kinds = list(QUOTA)
    for r in keep:
        cap[kinds.index(r["kind"])][r["bucket"]] += 1

    # maxflow: S -> kind -> bucket -> T
    K = len(kinds); N = 1 + K + 7 + 1; S = 0; T = N - 1
    din = Dinic(N)
    for i, k in enumerate(kinds): din.add(S, 1 + i, QUOTA[k])
    for i in range(K):
        for b in range(7): din.add(1 + i, 1 + K + b, cap[i][b])
    for b in range(7): din.add(1 + K + b, T, TARGET_BUCKETS[b])
    f = din.flow(S, T)
    print("maxflow", f, "of", sum(TARGET_BUCKETS))
    if f != sum(TARGET_BUCKETS):
        print("INFEASIBLE: need adjust quota", cap); return
    # read flows from kind->bucket edges: original capacity - residual
    alloc = [[0] * 7 for _ in range(K)]
    for i in range(K):
        for j in range(len(din.g[1 + i])):
            e = din.g[1 + i][j]
            if 1 + K <= e[0] < 1 + K + 7:
                b = e[0] - 1 - K
                # edge capacity is cap; residual e[1]
                alloc[i][b] = cap[i][b] - e[1]
    print(json.dumps({kinds[i]: alloc[i] for i in range(K)}, ensure_ascii=False))

    # pick candidates per cell, deterministic, doc cap 3
    chosen = []; docuse = collections.Counter()
    seed = "20261217-c2-select"
    DOC_CAP = 999  # no per-document cap; concentration recorded & disclosed (C1 had cap_doc=55)
    for i, k in enumerate(kinds):
        for b in range(7):
            need = alloc[i][b]
            if not need: continue
            pool = [r for r in keep if r["kind"] == k and r["bucket"] == b]
            pool.sort(key=lambda r: hashlib.sha256((seed + r["cid"]).encode()).hexdigest())
            took = 0
            for r in pool:
                if took >= need: break
                if docuse[r["doc_id"]] >= DOC_CAP: continue
                chosen.append(dict(r)); docuse[r["doc_id"]] += 1; took += 1
            if took < need:
                for r in pool:
                    if took >= need: break
                    if docuse[r["doc_id"]] >= DOC_CAP: continue
                    chosen.append(dict(r)); docuse[r["doc_id"]] += 1; took += 1
            if took < need: print("SHORT", k, b, need, took)
    print("chosen", len(chosen), "bykind", dict(collections.Counter(r["kind"] for r in chosen)))
    assert len(chosen) == 1000, len(chosen)
    # write
    with open(OUT, "w", encoding="utf-8") as f:
        for i, r in enumerate(chosen):
            r["seq"] = i
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dist = collections.Counter((r["kind"], r["bucket"]) for r in chosen)
    dist2 = collections.Counter(r["bucket"] for r in chosen)
    distk = collections.Counter(r["kind"] for r in chosen)
    print("dist", dict(dist2), dict(distk))
    print("docs", len(docuse), "maxdoc", max(docuse.values()))
    REC.write_text(json.dumps({"total": len(chosen), "bucket": dict(dist2), "kind": dict(distk),
                              "doc_count": len(docuse), "max_doc": max(docuse.values()),
                              "alloc": {kinds[i]: alloc[i] for i in range(K)},
                              "reject": dict(rej)}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
