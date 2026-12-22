# -*- coding: utf-8 -*-
"""23_unseen_map_audit: 未见映射口径重算（C2 全 1000 与 C2.1 partial 745 分列）。

映射方向统一「错→正」，不带 type / rule_id / 位置。
三种粒度：完整词对 (wrong, correct)、最小差异片段（去共同前后缀）、逐字符映射。
"""
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"
REL = HERE / "19_release_partial_v1"


def minfrag(w, c):
    n = min(len(w), len(c)); p = 0
    while p < n and w[p] == c[p]: p += 1
    s = 0
    while s < n - p and w[len(w) - 1 - s] == c[len(c) - 1 - s]: s += 1
    return w[p:len(w) - s if s else None], c[p:len(c) - s if s else None]


def collect(meta):
    out = {}
    for s in ["train", "validation", "holdout"]:
        ms = [m for m in meta if m["split"] == s]
        full = set(); frag = set(); chars = set(); evn = 0; sent = collections.Counter()
        for m in ms:
            for e in m["events"]:
                w, c = e["wrong"], e["correct"]; evn += 1
                full.add((w, c)); frag.add(minfrag(w, c)); sent["n"] += 1
                for i in range(len(w)):
                    if w[i] != c[i]: chars.add((w[i], c[i]))
        out[s] = {"full": full, "frag": frag, "chars": chars, "events": evn, "rows": len(ms)}
    return out


def stats(d, split, tr):
    ms = d[split]; full_seen = ms["full"] & tr["full"]; frag_seen = ms["frag"] & tr["frag"]; chars_seen = ms["chars"] & tr["chars"]
    # sentence-level: a sentence is "all unseen" if all its events' full pair unseen; partial unseen if some.
    return {"full": len(ms["full"]), "frag": len(ms["frag"]), "chars": len(ms["chars"]), "events": ms["events"], "rows": ms["rows"],
            "full_unseen": len(ms["full"] - tr["full"]), "frag_unseen": len(ms["frag"] - tr["frag"]),
            "chars_unseen": len(ms["chars"] - tr["chars"]),
            "full_seen": len(full_seen), "frag_seen": len(frag_seen), "chars_seen": len(chars_seen)}


def main():
    c2meta = [json.loads(x) for x in (C2 / "11_release/metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    res = HERE / "19_release_partial_v1" / "metadata.jsonl"
    pmeta = [json.loads(x) for x in res.read_text(encoding="utf-8").splitlines()]
    out = {}
    for name, meta in [("c2_1000", c2meta), ("c2_1_partial_745", pmeta)]:
        d = collect(meta); tr = d["train"]
        s = {sp: stats(d, sp, tr) for sp in ["validation", "holdout"]}
        # sentence-level stats for validation/holdout
        for sp in ["validation", "holdout"]:
            rows = [m for m in meta if m["split"] == sp]
            sf = [m for m in rows if any((e["wrong"], e["correct"]) not in tr["full"] for e in m["events"])]
            sm = [m for m in rows if any(minfrag(e["wrong"], e["correct"]) not in tr["frag"] for e in m["events"])]
            both = [m for m in rows if any((e["wrong"], e["correct"]) not in tr["full"] and minfrag(e["wrong"], e["correct"]) not in tr["frag"] for e in m["events"])]
            allun = [m for m in rows if m["events"] and all((e["wrong"], e["correct"]) not in tr["full"] for e in m["events"])]
            sc = [m for m in rows if any((e["wrong"][i], e["correct"][i]) not in tr["chars"] for e in m["events"] for i in range(len(e["wrong"])) if e["wrong"][i] != e["correct"][i])]
            s[sp].update({"sent_full_unseen": len(sf), "sent_frag_unseen": len(sm), "sent_both_unseen": len(both),
                           "sent_all_full_unseen": len(allun), "sent_char_unseen": len(sc)})
            # 新词对但旧字符替换（word pair unseen but every char substitution seen）
            newpair_oldchar = [m for m in rows if any((e["wrong"], e["correct"]) not in tr["full"] and
                                                       all((e["wrong"][i], e["correct"][i]) in tr["chars"] for i in range(len(e["wrong"])) if e["wrong"][i] != e["correct"][i])
                                                       for e in m["events"])]
            s[sp]["sent_newpair_oldchar"] = len(newpair_oldchar)
        out[name] = s
    (HERE / "23_unseen_map_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["c2_1_partial_745"], ensure_ascii=False)[:1500])
    print("C2 1000 claim:", out["c2_1000"]["validation"]["full_unseen"], out["c2_1000"]["holdout"]["full_unseen"])


if __name__ == "__main__":
    main()
