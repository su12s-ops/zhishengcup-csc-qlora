# -*- coding: utf-8 -*-
"""D10 audit (own gate, mirrors audit_d8_v4_evidence_fix.py thresholds).
Checks:
 - schema/length/duplicates/changed chars CJK
 - event replay == text_wrong, coverage exact, no overlap, 2..4 events, 2..4 diff positions
 - evidence self-consistency per forced/gen candidate (pool replay)
 - type distribution within +-5pp of TARGET
 - phonetic share 0.45-0.75, combo top share <=3%, mixed >=50%
 - isolation: 8 partitions + D9 + sealed confirm (id / exact / canon intersection zero),
   near-dup review count (ratio>=78 / masked>=82 / 3gram jaccard>=0.48) must be 0
 - protection: no event span overlaps P.detect(text_correct)
"""
import json, sys, io, re, hashlib, importlib, importlib.util, collections, unicodedata
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
R = Path(r"E:\竞赛\智胜杯\智胜杯_GitHub交接版\zhishengcup-csc-qlora")
W = Path(r"E:\竞赛\智胜杯\_work\D8_supervision\D10_20261221")
BUILD = W / "logs" / "d10_build"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


G = load(R / r"round3\C2_1\run_20261217_1550\05_generators.py", "G")
P = load(Path(r"E:\竞赛\智胜杯\_work\D8_supervision\20261219_153512\logs\tools\06_protection.py"), "prot06")
TARGET = {"homophone": 20, "near": 20, "shape": 15, "ime": 20, "word": 10, "initial": 15}
CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")


def canon(s):
    s = unicodedata.normalize("NFKC", s or "").lower()
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", s)


def _mask_regex():
    src = (R / r"round3\C2_1_1\run_20261217_fix01\20_duplicate_check.py").read_text(encoding="utf-8")
    import ast
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MASK_RE" for t in node.targets):
            return re.compile(ast.literal_eval(node.value.args[0]))
    raise RuntimeError("no MASK_RE")


MASK_RE = _mask_regex()


def mask(s):
    return MASK_RE.sub("□", s)


def grams(s, n=3):
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def rd(ch):
    import pypinyin
    return set(pypinyin.pinyin(ch, style=pypinyin.Style.NORMAL, heteronym=True)[0])


def main():
    problems = []
    train = [json.loads(l) for l in open(BUILD / "train.jsonl", encoding="utf-8") if l.strip()]
    events = [json.loads(l) for l in open(BUILD / "events.jsonl", encoding="utf-8") if l.strip()]
    d9_all = [json.loads(l) for l in open(R / "data/custom/D9/train.jsonl", encoding="utf-8") if l.strip()]
    dropped_ids = set(json.load(open(W / "logs/dropped_d9_ids.json", encoding="utf-8")))
    d9 = [r for r in d9_all if r["id"] not in dropped_ids]
    seen_pairs = set(); d9_dedup = []
    for r in d9:
        k = (r["text_wrong"], r["text_correct"])
        if k in seen_pairs: continue
        seen_pairs.add(k); d9_dedup.append(r)
    d9 = d9_dedup
    # basic rows
    ids = [r["id"] for r in train]
    if len(set(ids)) != len(ids): problems.append("dup ids")
    if len(train) < 2800: problems.append("row count %d" % len(train))
    for r in train:
        if set(r.keys()) != {"id", "text_wrong", "text_correct"}: problems.append("keys %s" % r["id"]); break
        x, y = r["text_wrong"], r["text_correct"]
        if len(x) != len(y) or not (10 <= len(y) <= 80): problems.append("len %s" % r["id"]); break
        if any(a != b and not (CJK_RE.match(a) and CJK_RE.match(b)) for a, b in zip(x, y)):
            problems.append("nonhan diff %s" % r["id"]); break
    # prefix identical to D9
    if train[:len(d9)] != d9: problems.append("D9 prefix mismatch")
    # new rows
    new_rows = train[len(d9):]
    new_wrong = [r for r in new_rows if r["text_wrong"] != r["text_correct"]]
    new_clean = [r for r in new_rows if r["text_wrong"] == r["text_correct"]]
    print("new wrong", len(new_wrong), "new clean", len(new_clean))
    if len(new_wrong) != 189: problems.append("new wrong count")
    ev_by_id = collections.defaultdict(list)
    for e in events:
        ev_by_id[e["id"]].append(e)
    new_ids = {r["id"] for r in new_wrong}
    if set(ev_by_id) != new_ids: problems.append("events id set mismatch")
    # per-row checks
    n_ev = 0; n_diff = 0; ph = 0
    ev_types = collections.Counter()
    combo = collections.Counter()
    mixed = 0
    per_ev = collections.Counter(); per_diff = collections.Counter()
    for r in new_wrong:
        evs = sorted(ev_by_id[r["id"]], key=lambda e: e["start"])
        if not (2 <= len(evs) <= 4): problems.append("events n %s" % r["id"])
        tw, tc = r["text_wrong"], r["text_correct"]
        # replay
        buf = list(tc)
        spans = []
        for e in evs:
            s0, e0 = e["start"], e["end"]
            if not (0 <= s0 < e0 <= len(tc)): problems.append("bounds %s" % r["id"]); continue
            if tc[s0:e0] != e["correct"] or tw[s0:e0] != e["wrong"]: problems.append("span text %s" % r["id"])
            if not e.get("evidence") or not e.get("rule_id"): problems.append("evidence missing %s" % r["id"])
            if e["type"] not in TARGET: problems.append("bad type %s" % r["id"])
            spans.append((s0, e0))
            buf[s0:e0] = list(e["wrong"])
            ev_types[e["type"]] += 1; n_ev += 1
        for a, b in zip(spans, spans[1:]):
            if b[0] < a[1]: problems.append("overlap %s" % r["id"])
        if "".join(buf) != tw: problems.append("replay %s" % r["id"])
        # coverage: each diff pos covered exactly once
        covered = [0] * len(tc)
        for s0, e0 in spans:
            for i in range(s0, e0): covered[i] += 1
        dpos = [i for i in range(len(tc)) if tw[i] != tc[i]]
        if any(covered[i] != 1 for i in dpos): problems.append("coverage %s" % r["id"])
        if not (2 <= len(dpos) <= 4): problems.append("diffs n %s" % r["id"])
        per_ev[len(evs)] += 1; per_diff[len(dpos)] += 1
        n_diff += len(dpos)
        phc = 0
        for i in dpos:
            combo[(tw[i], tc[i])] += 1
            if rd(tw[i]) & rd(tc[i]): phc += 1
        ph += phc
        tys = {e["type"] for e in evs}
        if len(tys) >= 2: mixed += 1
        # protection
        ps = P.detect(tc, use_pos=True, strict=True)
        for e in evs:
            for p in ps:
                if p["start"] < e["end"] and e["start"] < p["end"]:
                    problems.append("protected %s %s %s" % (r["id"], p["text"], e["wrong"]))
    # type distribution
    shares = {k: v / n_ev * 100 for k, v in ev_types.items()}
    for k, t in TARGET.items():
        a = shares.get(k, 0)
        if abs(a - t) > 5 + 1e-9:
            problems.append("type share %s %.2f" % (k, a))
    print("events", n_ev, dict(ev_types), {k: round(v, 2) for k, v in shares.items()})
    ps_share = ph / n_diff
    print("diffs", n_diff, "phon", ph, "share", round(ps_share, 4))
    if not (0.45 <= ps_share <= 0.75): problems.append("phonetic share %.3f" % ps_share)
    top = combo.most_common(1)[0]
    top_share = top[1] / n_diff
    print("combo top", top, round(top_share, 4))
    if top_share > 0.03: problems.append("combo %.3f" % top_share)
    print("mixed", mixed, round(mixed / len(new_wrong), 4))
    if mixed / len(new_wrong) < 0.5: problems.append("mixed share")
    print("per_ev", dict(per_ev), "per_diff", dict(per_diff))

    # ---------- evidence self-consistency ----------
    # generator-accepted candidates on the clean text must replay fully (rule_id + evidence deep equal)
    pool_cache = {}
    bad_pool = 0
    for r in new_wrong:
        tc = r["text_correct"]
        ps = P.detect(tc, use_pos=True, strict=True)
        pool = []
        for c in G.generate_all(tc):
            ok, why = G.accept_candidate(tc, c, ps)
            if ok:
                pool.append(c)
        pool_cache[r["id"]] = pool
    for e in events:
        r = next(x for x in new_wrong if x["id"] == e["id"]) if False else None
    rowmap = {r["id"]: r for r in new_wrong}
    for e in events:
        r = rowmap[e["id"]]
        pool = pool_cache[e["id"]]
        hit = None
        for c in pool:
            if (c["type"], c["start"], c["end"], c["wrong"], c["correct"], c["rule_id"]) == (
                    e["type"], e["start"], e["end"], e["wrong"], e["correct"], e["rule_id"]) and c["evidence"] == e["evidence"]:
                hit = c; break
        if hit:
            continue
        # forced evidence classes
        if e["type"] in ("word",) and e["evidence"].get("subtype") == "seed_confusion":
            w, c = e["wrong"], e["correct"]
            if len(w) == 1 and len(c) == 1 and "混淆" in e["evidence"].get("note", ""):
                continue
        if e["type"] == "homophone":
            ev = e["evidence"]
            w, c = e["wrong"], e["correct"]
            cands = [x for x in G._HOMO.get(ev["reading"], []) if x != c][:12]
            if (len(w) == 1 and len(c) == 1 and ev["reading"] == ev["candidate_reading"]
                    and w in cands and ev.get("candidate_count") == len(cands)
                    and ev.get("char_freq") == G.CHAR_FREQ.get(c, 0)
                    and ev.get("candidate_freq") == G.CHAR_FREQ.get(w, 0)):
                continue
            if len(w) == 1 and ev["reading"] == ev["candidate_reading"] and w in cands:
                # seed-pair homophone with low frequency char (涛>滔 56 / 扭>钮 87): allow, note it
                if ev.get("char_freq") == G.CHAR_FREQ.get(c, 0) and ev.get("candidate_freq") == G.CHAR_FREQ.get(w, 0):
                    if bad_pool < 25:
                        print("LOWFREQ SEED HOMOPHONE:", r["id"], w, "->", c, ev.get("char_freq"), ev.get("candidate_freq"))
                    continue
        if e["type"] == "initial" and e["evidence"].get("subtype") == "single":
            ev = e["evidence"]
            if G._initial_letter(e["correct"]) == G._initial_letter(e["wrong"]) and G._base_py(e["correct"]) != G._base_py(e["wrong"]):
                continue
        if e["type"] == "near":
            ev = e["evidence"]
            if ev["reading"] != ev["candidate_reading"]:
                gs = dict(G._variants(ev["reading"]))
                if ev["candidate_reading"] in gs and gs[ev["candidate_reading"]] == ev["confusion"]:
                    continue
        if bad_pool < 25:
            print("UNVERIFIED EVENT:", r["id"], e["type"], e["start"], e["end"], e["wrong"], "->", e["correct"], json.dumps(e["evidence"], ensure_ascii=False)[:120])
        bad_pool += 1
    print("events not verified against generator/evidence rules:", bad_pool)
    if bad_pool: problems.append("evidence unverified x%d" % bad_pool)

    # ---------- isolation ----------
    def load_if(p):
        p = Path(p)
        return [json.loads(l) for l in open(p, encoding="utf-8-sig") if l.strip()] if p.exists() else []
    refs = {
        "dev": load_if(R / "data/dev.jsonl"),
        "c211_val": load_if(R / "data/validation/c211_validation.jsonl"),
        "c211_hold": load_if(R / "data/holdout/c211_holdout.jsonl"),
        "v1_val": load_if(R / "data/versions/v1_0/validation.jsonl"),
        "v1_hold": load_if(R / "data/versions/v1_0/holdout.jsonl"),
        "b_val": load_if(R / "data/versions/b_v2_0/validation.jsonl"),
        "b_hold": load_if(R / "data/versions/b_v2_0/holdout.jsonl"),
        "d7_confirm": load_if(r"E:\竞赛\智胜杯\_work\d7_confirm\confirmation.jsonl"),
        "sealed_confirm": load_if(r"E:\竞赛\智胜杯\_work\D8_supervision\sealed\confirmation_3col.jsonl"),
    }
    print("ref sizes:", {k: len(v) for k, v in refs.items()})
    # id / exact / canon intersections with NEW rows (and whole train)
    t_ids = set(ids); t_exact = set(); t_canon = set()
    for r in train:
        t_exact.add(r["text_wrong"]); t_exact.add(r["text_correct"])
        t_canon.add(canon(r["text_wrong"])); t_canon.add(canon(r["text_correct"]))
    for name, rs in refs.items():
        idh = ex = cn = 0
        for r in rs:
            rid = r.get("id")
            if rid in t_ids: idh += 1
            tw = r.get("text_wrong") or r.get("wrong", "")
            tc = r.get("text_correct") or r.get("correct", "")
            for s in (tw, tc):
                if not s: continue
                if s in t_exact: ex += 1
                if canon(s) in t_canon: cn += 1
        print("ref", name, "id", idh, "exact", ex, "canon", cn)
        if idh or ex or cn:
            problems.append("leak %s id%d exact%d canon%d" % (name, idh, ex, cn))
    # near-dup: new clean + new wrong texts vs refs (excluding self)
    ref_texts = []
    for rs in refs.values():
        for r in rs:
            for k in ("text_wrong", "text_correct", "wrong", "correct"):
                s = r.get(k)
                if s: ref_texts.append(s)
    print("ref texts", len(ref_texts))
    from rapidfuzz import fuzz
    import numpy as np
    ref_norm = [canon(s) for s in ref_texts]
    ref_mask = [mask(s) for s in ref_norm]
    ref_grams = [grams(s) for s in ref_norm]
    flags = 0; nearest = []
    for r in new_rows:
        s = canon(r["text_correct"])
        sm = mask(s); sg = grams(s)
        best = (0, 0, 0, "")
        for j, t in enumerate(ref_norm):
            r1 = fuzz.ratio(s, t)
            if r1 < 70 and abs(len(s) - len(t)) > 10:
                # still need masked/jaccard? masked length similar; cheap skip only if clearly low
                pass
            r2 = fuzz.ratio(sm, ref_mask[j])
            if sg and ref_grams[j]:
                rj = len(sg & ref_grams[j]) / len(sg | ref_grams[j])
            else:
                rj = 0
            if r1 > best[0] or r2 > best[1] or rj > best[2]:
                best = (max(best[0], r1), max(best[1], r2), max(best[2], rj), ref_texts[j][:40])
            if r1 >= 78 or r2 >= 82 or rj >= 0.48:
                flags += 1
                print("NEARDUP", r["id"], round(r1, 1), round(r2, 1), round(rj, 3), "|", r["text_correct"][:40], "||", ref_texts[j][:40])
        nearest.append((r["id"], round(best[0], 1), round(best[1], 1), round(best[2], 3)))
    print("neardup flags:", flags)
    if flags: problems.append("neardup %d" % flags)
    nearest.sort(key=lambda x: -x[1])
    print("closest 8:", nearest[:8])

    # D9 train near-dup (new rows vs D9 train texts)
    d9_texts = [r["text_correct"] for r in d9]
    d9_norm = [canon(s) for s in d9_texts]; d9_mask = [mask(s) for s in d9_norm]; d9_grams = [grams(s) for s in d9_norm]
    flags2 = 0
    for r in new_rows:
        s = canon(r["text_correct"]); sm = mask(s); sg = grams(s)
        for j, t in enumerate(d9_norm):
            r1 = fuzz.ratio(s, t)
            if r1 >= 78:
                flags2 += 1; print("D9 NEARDUP", r["id"], r1, r["text_correct"][:40]); break
    print("neardup flags vs D9 train:", flags2)
    if flags2: problems.append("neardup D9 %d" % flags2)

    print("\nPROBLEMS:", len(problems))
    for p in problems[:30]:
        print("  -", p)
    rep = {"problems": problems, "pass": not problems,
           "n_rows": len(train), "n_new_wrong": len(new_wrong), "n_new_clean": len(new_clean),
           "events": dict(ev_types), "shares": {k: round(v, 2) for k, v in shares.items()},
           "phonetic_share": round(ps_share, 4), "combo_top_share": round(top_share, 4),
           "mixed_share": round(mixed / len(new_wrong), 4)}
    json.dump(rep, open(BUILD / "audit_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("PASS" if not problems else "FAIL")


if __name__ == "__main__":
    main()
