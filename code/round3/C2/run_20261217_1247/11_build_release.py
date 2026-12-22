# -*- coding: utf-8 -*-
"""Build C2 release files (train/validation/holdout.jsonl + metadata etc) from plan."""
import json, hashlib, collections, statistics, sys, importlib.util
from pathlib import Path

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
_spec = importlib.util.spec_from_file_location("P", RUN / "06_protection.py")
P = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(P)
OUT = RUN / "11_release"
OUT.mkdir(exist_ok=True)

rows = [json.loads(x) for x in (RUN / "10_classified.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
plan = json.loads((RUN / "10_event_plan_combos.json").read_text(encoding="utf-8"))
pool = [json.loads(x) for x in (RUN / "05_candidate_pool_clean.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
for i, c in enumerate(pool): c["uid"] = i
uid2c = {c["uid"]: c for c in pool}

correct_sets = {sp: set(v) for sp, v in plan["correct"].items()}
choice = {int(k): v for k, v in plan["choice"].items()}


def sha(s): return hashlib.sha256(s.encode()).hexdigest()


def runs_of(ds):
    s = set(ds); return sum(1 for i in ds if i - 1 not in s)


def difficulty(events, diff, runs, types, text):
    ts = set(types); ev = len(events)
    if len(ts) == 1 and ts <= {"homophone", "shape"} and max(len(e["correct"]) for e in events) == 1:
        return "明显错字", "单字同音/形近，错字不成词"
    if all(len(e["correct"]) == 1 for e in events) and ts <= {"homophone", "near", "shape", "initial"}:
        return "音形混淆", "单字音近/形近/首字母混淆"
    if ts <= {"ime", "word"}:
        return "上下文消歧", "整词误选或词语混淆，需上下文判别"
    return "复杂混合", "跨类混合、多事件或长距离"


def combo_label(events):
    if not events: return "正确"
    if len(set(e["rule_id"] for e in events)) != len(events): return "重复"
    if len(events) == 1: return "单事件"
    t = set(e["type"] for e in events)
    if len(t) == 1: return "同类多错"
    if len(t) == 2: return "两类混合"
    return "三类及以上混合"


out_rows = {"train": [], "validation": [], "holdout": []}
meta = []
rules_used = {}
for r in rows:
    seq = r["seq"]; sp = r["split"]; cid = f"C2-{seq:04d}"; text = r["text"]
    if seq in correct_sets[sp]:
        w = text; event_list = []; diff = []; rc = 0; ec = 0; tc = 0; comb = "正确"; diffc = "正确"; basis = "原文保持"
    else:
        uids = choice[seq]
        arr = list(text); evs = []
        for u in uids:
            c = uid2c[u]
            arr[c["start"]:c["end"]] = c["wrong"]
            ev = {"start": c["start"], "end": c["end"], "correct": c["correct"], "wrong": c["wrong"],
                  "type": c["type"], "rule_id": c["rule_id"], "evidence": c.get("evidence", {}),
                  "aux": c.get("aux", [])}
            ev["basis"] = {
                "homophone": "相同含调读音，常用异字",
                "near": "相邻声母/韵母混淆组",
                "shape": "形近字表/部件笔画",
                "ime": "无调同音完整拼音索引的同长词",
                "word": "词语混淆与搭配规则",
                "initial": "声母首字母相同、完整拼音不同"}[c["type"]]
            evs.append(ev)
            if c["rule_id"] not in rules_used: rules_used[c["rule_id"]] = (c["type"], c["correct"], c["wrong"])
        w = "".join(arr)
        diff = [i for i in range(len(text)) if w[i] != text[i]]
        rc = runs_of(diff); ec = len(evs); tc = len(set(e["type"] for e in evs)); comb = combo_label(evs)
        diffc, basis = difficulty(evs, diff, rc, [e["type"] for e in evs], text)
        event_list = evs
    # sanity: every actual diff position is inside an event span (event span may include unchanged chars)
    cov = set()
    for e in event_list: cov.update(range(e["start"], e["end"]))
    assert set(diff) <= cov, (cid, cov, diff)
    assert all(w[i] == text[i] for i in range(len(text)) if i not in cov), cid
    m = {
        "id": cid, "seq": seq, "split": sp,
        "source_id": r["kind"], "domain": r["domain"], "genre": r["genre"],
        "doc_id": r["doc_id"], "title": r.get("title"), "url": r.get("url"),
        "snapshot_sha256": r.get("snapshot_sha256"), "para": r.get("para"), "sent": r.get("sent"),
        "text_correct_sha256": sha(text), "text_wrong_sha256": sha(w), "len": len(text),
        "bucket": f"{10+10*r['bucket']}-{19+10*r['bucket']}",
        "events": event_list, "diff": diff, "diff_count": len(diff), "runs": rc, "run_count": rc,
        "event_count": ec, "type_count": tc, "combination": comb,
        "difficulty": diffc, "difficulty_basis": basis,
        "protected_spans": P.detect(text),
        "audit_status": "program_verified_pending_blind",
    }
    # every diff position must be outside the independently re-detected protected scope
    hit = [d for d in diff if any(p["start"] <= d < p["end"] for p in m["protected_spans"])]
    assert not hit, (cid, hit)
    meta.append(m)
    out_rows[sp].append({"id": cid, "text_wrong": w, "text_correct": text})

for sp in out_rows:
    with open(OUT / f"{sp}.jsonl", "w", encoding="utf-8") as f:
        for x in out_rows[sp]: f.write(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n")
with open(OUT / "metadata.jsonl", "w", encoding="utf-8") as f:
    for x in meta: f.write(json.dumps(x, ensure_ascii=False) + "\n")
# rules actually used
with open(OUT / "rules_used.jsonl", "w", encoding="utf-8") as f:
    for rid, (t, a, b) in sorted(rules_used.items()):
        f.write(json.dumps({"rule_id": rid, "type": t, "correct": a, "wrong": b}, ensure_ascii=False) + "\n")

print("built", {k: len(v) for k, v in out_rows.items()}, "meta", len(meta))
print("correct", sum(1 for m in meta if m["event_count"] == 0), "wrong", sum(1 for m in meta if m["event_count"] > 0))
print("diff", collections.Counter(m["diff_count"] for m in meta if m["event_count"] > 0))
print("runs", collections.Counter(m["run_count"] for m in meta if m["event_count"] > 0))
print("events", collections.Counter(e["type"] for m in meta for e in m["events"]))
print("eventcount", collections.Counter(m["event_count"] for m in meta if m["event_count"] > 0))
print("comb", collections.Counter(m["combination"] for m in meta))
print("difficulty", collections.Counter(m["difficulty"] for m in meta))
