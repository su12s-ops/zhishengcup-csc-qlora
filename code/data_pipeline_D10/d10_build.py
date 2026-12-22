# -*- coding: utf-8 -*-
"""D10 builder: D9 train verbatim + 189 new wrong rows (63 seed pairs x 3) + 47 new clean rows.

Writes to W\logs\d10_build\ : train.jsonl, validation.jsonl, holdout.jsonl, events.jsonl,
stats.json, new_wrong_rows.jsonl, new_clean_rows.jsonl
"""
import json, sys, io, os, re, hashlib, importlib.util, collections
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
R = Path(r"E:\竞赛\智胜杯\智胜杯_GitHub交接版\zhishengcup-csc-qlora")
W = Path(r"E:\竞赛\智胜杯\_work\D8_supervision\D10_20261221")
OUT = W / "logs" / "d10_build"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


G = load(R / r"round3\C2_1\run_20261217_1550\05_generators.py", "G")
P = load(Path(r"E:\竞赛\智胜杯\_work\D8_supervision\20261219_153512\logs\tools\06_protection.py"), "prot06")
S = load(W / r"scripts\d10_sentences.py", "SENT")
CF = G.CHAR_FREQ
CR = G.CHAR_READINGS

FORCED_TYPE = {
    # homophone class (same toned reading, honest)
    "再>在": "homophone", "涛>滔": "homophone", "扭>钮": "homophone",
    # initial class
    "薄>簿": "initial", "死>是": "initial",
    # near class
    "浓>隆": "near",
}
# remaining forced pairs -> word (tone-diff single-char / word confusion)
FORCED_WORD = ["竞>经", "咧>列", "着>者", "活>或", "抑>一", "附>符", "圆>远",
               "谁>维", "盛>成", "堤>是", "稳>隐", "咨>次", "粗>组", "碾>展"]

TARGET = {"homophone": 0.20, "near": 0.20, "shape": 0.15, "ime": 0.20, "word": 0.10, "initial": 0.15}
N_TARGET = 470
PAIR_CAP = 12


def sha(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def canon_han(s):
    return re.sub(r"[^\u4e00-\u9fff]", "", s)


def pypinyin_set(ch):
    import pypinyin
    return set(pypinyin.pinyin(ch, style=pypinyin.Style.NORMAL, heteronym=True)[0])


def diff_positions(a, b):
    """positions where wrong(a) differs from correct(b)"""
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def make_forced_ev(key, text, target):
    w, c = key.split(">")
    t = FORCED_TYPE.get(key, "word")
    rr = G.context_readings(text)
    if t == "homophone":
        rc = rr[target]
        cands2 = [x for x in G._HOMO.get(rc, []) if x != c][:12]
        assert w in cands2, (key, "not in homo top12", rc, cands2[:5])
        assert rc == CR.get(w) or rc == CR.get(c), (key, rc, CR.get(w), CR.get(c))
        ev = {"reading": rc, "candidate_reading": rc, "candidate_count": len(cands2),
              "char_freq": CF.get(c, 0), "candidate_freq": CF.get(w, 0)}
    elif t == "initial":
        assert G._initial_letter(c) == G._initial_letter(w) and G._base_py(c) != G._base_py(w), (key, G._base_py(c), G._base_py(w))
        ev = {"reading": rr[target], "candidate_initial": G._initial_letter(c),
              "candidate_reading": CR.get(w, ""), "subtype": "single"}
    elif t == "near":
        rw = CR.get(w)
        conf = None
        for v, g in G._variants(rr[target]):
            if v == rw:
                conf = g; vv = v; break
        assert conf is not None, (key, rr[target], rw)
        ev = {"reading": rr[target], "candidate_reading": vv, "confusion": conf,
              "candidate_count": len(G._HOMO.get(vv, []))}
    else:
        ev = {"subtype": "seed_confusion", "wrong": w, "correct": c,
              "note": "dev 高频混淆字对 %s；语境词 %s" % (key, "")}
    return {"type": t, "start": target, "end": target + 1, "wrong": w, "correct": c,
            "rule_id": sha(t + "|" + c + ">" + w), "evidence": ev, "ndiff": 1, "forced": True}


def main():
    rows = S.S
    assert len(rows) == 189
    OUT.mkdir(parents=True, exist_ok=True)

    items = []   # per sentence: clean text, key, host, target, anchor, extras
    for i, x in enumerate(rows):
        key = x["key"]; host = x["host"]; text = x["text"]
        w, c = key.split(">")
        hpos = text.find(host)
        assert hpos >= 0, (key, host, text)
        assert text.count(host) == 1, (key, host)
        target = hpos + host.rfind(c)
        assert text[target] == c, (key, host, text, target)
        ps = P.detect(text, use_pos=True, strict=True)
        cands = []
        for cc in G.generate_all(text):
            ok, why = G.accept_candidate(text, cc, ps)
            if not ok:
                continue
            d = [k for k in range(len(cc["wrong"])) if cc["wrong"][k] != cc["correct"][k]]
            if not d:
                continue
            cands.append({"type": cc["type"], "start": cc["start"], "end": cc["end"],
                          "wrong": cc["wrong"], "correct": cc["correct"],
                          "rule_id": cc["rule_id"], "evidence": cc["evidence"],
                          "ndiff": len(d), "forced": False})
        # anchor
        hits = []
        for cd in cands:
            for k in range(len(cd["wrong"])):
                if cd["wrong"][k] == w and cd["correct"][k] == c and cd["start"] + k == target:
                    hits.append(cd); break
        anchor = None
        if hits:
            hits.sort(key=lambda cd: (cd["ndiff"], cd["type"], cd["start"]))
            anchor = dict(hits[0])
        else:
            anchor = make_forced_ev(key, text, target)
            if anchor["type"] == "word":
                anchor["evidence"]["note"] = anchor["evidence"]["note"] + host
        items.append({"idx": i, "key": key, "host": host, "text": text, "target": target,
                      "protects": ps, "cands": cands, "anchor": anchor, "extras": []})

    # ---- anchor stats
    a_cnt = collections.Counter(it["anchor"]["type"] for it in items)
    print("anchor types:", dict(a_cnt))
    print("anchor forced:", sum(1 for it in items if it["anchor"]["forced"]),
          collections.Counter(it["key"] for it in items if it["anchor"]["forced"]).most_common(30))

    # ---- targets
    N = N_TARGET
    target_cnt = {}
    keys = list(TARGET)
    s = 0
    for k in keys:
        v = int(round(TARGET[k] * N))
        target_cnt[k] = v; s += v
    # adjust to sum N
    diff = N - s
    target_cnt["shape"] += diff
    print("event targets:", target_cnt, sum(target_cnt.values()))
    deficits = {k: target_cnt[k] - a_cnt.get(k, 0) for k in keys}
    print("deficits after anchors:", deficits)

    # ---- pair cap accounting (char pairs over diffs)
    pair_cnt = collections.Counter()
    for it in items:
        ev = it["anchor"]
        for k in range(len(ev["wrong"])):
            if ev["wrong"][k] != ev["correct"][k]:
                pair_cnt[(ev["wrong"][k], ev["correct"][k])] += 1

    def cur_events(it):
        return 1 + len(it["extras"])

    def cur_diffs(it):
        n = it["anchor"]["ndiff"]
        for e in it["extras"]:
            n += e["ndiff"]
        return n

    def span_ok(it, cd):
        # no overlap with anchor or extras
        for e in [it["anchor"]] + it["extras"]:
            if cd["start"] < e["end"] and e["start"] < cd["end"]:
                return False
        return True

    # candidate pool per sentence per type
    pool = []
    for it in items:
        byt = collections.defaultdict(list)
        for cd in it["cands"]:
            if cd["type"] not in ("homophone", "near", "shape", "initial", "ime"):
                continue
            if cd["type"] in ("homophone", "near", "shape", "initial"):
                if cd["ndiff"] != 1:
                    continue
                cch, wch = cd["correct"], cd["wrong"]
                if CF.get(cch, 0) < 800 or CF.get(wch, 0) < 800:
                    continue
            else:
                if cd["ndiff"] > 2:
                    continue
                if not all(CF.get(a, 0) >= 800 and CF.get(b, 0) >= 800 for a, b in zip(cd["correct"], cd["wrong"])):
                    continue
            if not span_ok(it, cd):
                continue
            byt[cd["type"]].append(cd)
        pool.append(byt)

    # phonetic set cache
    ph_cache = {}

    def diffs_of(cd):
        return [(cd["wrong"][k], cd["correct"][k]) for k in range(len(cd["wrong"])) if cd["wrong"][k] != cd["correct"][k]]

    def is_phon(pair):
        if pair not in ph_cache:
            ph_cache[pair] = bool(pypinyin_set(pair[0]) & pypinyin_set(pair[1]))
        return ph_cache[pair]

    # greedy allocation with per-sentence fairness: every sentence must end with 2..4 events
    types_order = ["near", "shape", "homophone", "initial", "ime"]

    def try_add(i, t):
        it = items[i]
        if cur_events(it) >= 4 or deficits[t] <= 0:
            return False
        for cd in pool[i].get(t, []):
            if cur_diffs(it) + cd["ndiff"] > 4 or cur_events(it) + 1 > 4:
                continue
            if not span_ok(it, cd):
                continue
            if any(pair_cnt[pr] + 1 > PAIR_CAP for pr in diffs_of(cd)):
                continue
            it["extras"].append(cd)
            for pr in diffs_of(cd):
                pair_cnt[pr] += 1
            deficits[t] -= 1
            return True
        return False

    # stage 1: bring every sentence to >=2 events (one extra), pick largest-deficit available type
    for i in range(len(items)):
        it = items[i]
        while cur_events(it) < 2:
            cand_types = sorted([t for t in types_order if deficits[t] > 0],
                                key=lambda t: -deficits[t])
            ok = False
            for t in cand_types:
                if try_add(i, t):
                    ok = True; break
            if not ok:
                break
    left = sum(v for v in deficits.values())
    print("after fairness pass, deficits:", {k: v for k, v in deficits.items() if v > 0}, "total left", left)
    # stage 2: round-robin fill remaining quotas up to 4 events / 4 diffs per sentence
    rnd = 0
    while any(v > 0 for v in deficits.values()) and rnd < 40:
        rnd += 1
        added = 0
        for i in range(len(items)):
            for t in types_order:
                if deficits[t] > 0 and try_add(i, t):
                    added += 1
                    break
        print("round", rnd, "deficits", {k: v for k, v in deficits.items() if v > 0}, "added", added)
        if added == 0:
            break

    # if deficits remain, shrink N so targets match actual counts
    ev_cnt = collections.Counter()
    diff_cnt = collections.Counter()
    for it in items:
        for e in [it["anchor"]] + it["extras"]:
            ev_cnt[e["type"]] += 1
            diff_cnt[e["type"]] += e["ndiff"]
    total_events = sum(ev_cnt.values())
    print("actual events:", dict(ev_cnt), "total", total_events)
    print("types mix:", {k: round(v / total_events, 4) for k, v in ev_cnt.items()})

    # ---- assemble rows + events
    new_rows = []
    all_events = []
    for i, it in enumerate(items):
        evs = [it["anchor"]] + it["extras"]
        evs.sort(key=lambda e: e["start"])
        text = it["text"]
        tw = list(text)
        for e in evs:
            s0, e0 = e["start"], e["end"]
            assert text[s0:e0] == e["correct"], (it["key"], s0, e0, text[s0:e0], e["correct"])
            tw[s0:e0] = list(e["wrong"])
        tw = "".join(tw)
        rid = "D10-%04d" % (i + 1)
        assert tw != text
        npos = sum(1 for a, b in zip(tw, text) if a != b)
        assert 2 <= npos <= 4, (rid, npos)
        assert 2 <= len(evs) <= 4, (rid, len(evs))
        new_rows.append({"id": rid, "text_wrong": tw, "text_correct": text})
        for e in evs:
            all_events.append({"id": rid, "start": e["start"], "end": e["end"],
                               "wrong": e["wrong"], "correct": e["correct"],
                               "type": e["type"], "evidence": e["evidence"],
                               "rule_id": e["rule_id"]})
        it["row_id"] = rid

    # clean rows: 47 authored texts chosen deterministically + K survivor texts from clean_pool_v2.json
    def hkey(i):
        return hashlib.sha256(("20261222|D10-%04d" % (i + 1)).encode()).hexdigest()
    sel = sorted(range(len(items)), key=hkey)[:47]
    clean_rows = []
    for n, i in enumerate(sorted(sel)):
        clean_rows.append({"id": "D10-CLEAN-%03d" % (n + 1), "text_wrong": items[i]["text"],
                           "text_correct": items[i]["text"]})
    # D9 rows that collide with the 9 reference partitions (id/exact/canon) are dropped so the whole D10 train is clean
    d9_all = [json.loads(l) for l in open(R / "data/custom/D9/train.jsonl", encoding="utf-8") if l.strip()]
    dropped_ids = set(json.load(open(W / "logs/dropped_d9_ids.json", encoding="utf-8")))
    d9 = [r for r in d9_all if r["id"] not in dropped_ids]
    # project.py build_data rejects duplicate (text_wrong, text_correct) pairs inside a split; D9 has 23 such pairs
    seen_pairs = set(); d9_dedup = []
    for r in d9:
        k = (r["text_wrong"], r["text_correct"])
        if k in seen_pairs:
            continue
        seen_pairs.add(k); d9_dedup.append(r)
    print("D9 kept", len(d9), "after dedup", len(d9_dedup), "dropped dup", len(d9) - len(d9_dedup))
    d9 = d9_dedup
    print("dropped", len(d9_all) - len(d9))
    d9_clean = sum(1 for r in d9 if r["text_wrong"] == r["text_correct"])
    n_retained_wrong = len(d9) - d9_clean
    # required survivor clean count so clean ratio ~16.5%
    pool = json.load(open(W / "logs/clean_pool_v2.json", encoding="utf-8"))
    used_canon = {canon_han(r["text_wrong"]) for r in d9} | {canon_han(r["text_correct"]) for r in d9}
    used_canon |= {canon_han(r["text_wrong"]) for r in new_rows} | {canon_han(r["text_correct"]) for r in new_rows}
    pool2 = [t for t in pool if canon_han(t) not in used_canon]
    pool2.sort(key=lambda t: hashlib.sha256(("20261222|clean|" + t).encode()).hexdigest())
    base_wrong = n_retained_wrong + len(new_rows)
    base_clean = d9_clean + len(clean_rows)
    best_k = 0; best_gap = 9
    for k in range(0, len(pool2) + 1):
        gap = abs((base_clean + k) / (base_wrong + base_clean + k) - 0.165)
        if gap < best_gap:
            best_gap = gap; best_k = k
    for j in range(best_k):
        t = pool2[j]
        clean_rows.append({"id": "D10-CLEAN-%03d" % (len(clean_rows) + 1),
                           "text_wrong": t, "text_correct": t})
    print("survivor clean rows:", best_k, "total new clean:", len(clean_rows))
    # ---- write
    train = d9 + new_rows + clean_rows
    val_bytes = (R / "data/custom/D9/validation.jsonl").read_bytes()
    hol_bytes = (R / "data/custom/D9/holdout.jsonl").read_bytes()
    with open(OUT / "train.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "validation.jsonl").write_bytes(val_bytes)
    (OUT / "holdout.jsonl").write_bytes(hol_bytes)
    with open(OUT / "events.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for e in all_events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # ---- stats
    diff_total = 0
    ph_total = 0
    for r in new_rows:
        a, b = r["text_wrong"], r["text_correct"]
        for x, y in zip(a, b):
            if x != y:
                diff_total += 1
                if pypinyin_set(x) & pypinyin_set(y):
                    ph_total += 1
    mixed = sum(1 for it in items if len({it["anchor"]["type"]} | {e["type"] for e in it["extras"]}) >= 2)
    # combo top share over diff positions of new rows
    combo = collections.Counter()
    for r in new_rows:
        for x, y in zip(r["text_wrong"], r["text_correct"]):
            if x != y:
                combo[(x, y)] += 1
    top_pair, top_n = combo.most_common(1)[0]
    stats = {
        "n_rows": len(train), "n_new_wrong": len(new_rows), "n_new_clean": len(clean_rows),
        "clean_rows_total": sum(1 for r in train if r["text_wrong"] == r["text_correct"]),
        "events": dict(ev_cnt), "events_total": total_events,
        "event_shares": {k: round(v / total_events, 4) for k, v in ev_cnt.items()},
        "diff_positions": diff_total, "phonetic_positions": ph_total,
        "phonetic_share": round(ph_total / diff_total, 4),
        "mixed_sentences": mixed, "mixed_share": round(mixed / len(items), 4),
        "combo_top": [top_pair[0], top_pair[1], top_n, round(top_n / diff_total, 4)],
        "per_sentence_events": dict(collections.Counter(len([it["anchor"]] + it["extras"]) for it in items)),
        "per_sentence_diffs": dict(collections.Counter(sum(1 for a, b in zip(r["text_wrong"], r["text_correct"]) if a != b) for r in new_rows)),
        "anchor_types": dict(a_cnt),
        "forced_pairs": sorted(set(it["key"] for it in items if it["anchor"]["forced"])),
        "sha_train": hashlib.sha256((OUT / "train.jsonl").read_bytes()).hexdigest(),
        "sha_events": hashlib.sha256((OUT / "events.jsonl").read_bytes()).hexdigest(),
    }
    with open(OUT / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    # keep per-item detail for later audit/inspection
    det = [{"id": it["row_id"], "key": it["key"], "host": it["host"], "text": it["text"],
            "events": [[e["type"], e["start"], e["end"], e["wrong"], e["correct"], e.get("forced", False)]
                       for e in sorted([it["anchor"]] + it["extras"], key=lambda e: e["start"])]}
           for it in items]
    with open(OUT / "detail.json", "w", encoding="utf-8") as f:
        json.dump(det, f, ensure_ascii=False, indent=0)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
