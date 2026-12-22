# -*- coding: utf-8 -*-
"""C2 independent verifier: reads only the exported files and recomputes everything.

Usage: python 12_verify_release.py [release_dir]
Exit 0 only when no hard error; writes verification_report.json next to release_dir (or RUN if default).
"""
import json, sys, hashlib, collections, importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_sp = importlib.util.spec_from_file_location("C2PROTECT", HERE / "06_protection.py")
P = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(P)
REL = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "11_release"
OUT = REL / "verification_report.json"

required_row_keys = {"id", "text_wrong", "text_correct"}
SPLITS = ["train", "validation", "holdout"]
TYPES = {"homophone", "near", "shape", "ime", "word", "initial"}
BOUNDS = [(10, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 70), (71, 80)]

errors = []
warns = []


def err(tag, msg):
    errors.append({"tag": tag, "msg": str(msg)})


def load_jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    rows = {k: load_jl(REL / f"{k}.jsonl") for k in SPLITS}
    meta = load_jl(REL / "metadata.jsonl")
    mid = {m["id"]: m for m in meta}
    if len(mid) != len(meta): err("meta", "duplicate metadata id")

    total = sum(len(v) for v in rows.values())
    if total != 1000: err("count", f"total rows {total}")
    if [len(rows[k]) for k in SPLITS] != [800, 100, 100]: err("count", [len(rows[k]) for k in SPLITS])

    allids = []
    for k in SPLITS:
        for r in rows[k]:
            allids.append(r["id"])
            if set(r.keys()) != required_row_keys: err("field", (k, r["id"], list(r.keys())))
    if len(allids) != len(set(allids)): err("id", "duplicate ids")
    if set(allids) != set(mid): err("id", "metadata ids != row ids")

    # ---- per-row checks ----
    lens = []; dc = collections.Counter(); rc = collections.Counter(); ec = collections.Counter()
    tchoice = collections.Counter(); comb = collections.Counter(); diff_stats = collections.Counter()
    all_docs = collections.defaultdict(set)
    text_correct_set = collections.Counter(); text_wrong_set = collections.Counter()
    seen4 = 0
    for k in SPLITS:
        for r in rows[k]:
            rid = r["id"]; w = r["text_wrong"]; c = r["text_correct"]; m = mid[rid]
            if m.get("split") != k: err("meta_split", rid)
            if not (10 <= len(c) <= 80): err("len_range", rid)
            if len(w) != len(c): err("len_equal", rid)
            if w == c:
                if m["event_count"] != 0 or m["events"]: err("clean_events", rid)
            if sha_text(c) != m.get("text_correct_sha256"): err("hash_correct", rid)
            if sha_text(w) != m.get("text_wrong_sha256"): err("hash_wrong", rid)
            if len(c) != m.get("len"): err("meta_len", rid)
            lens.append(len(c))
            dpos = [i for i in range(len(c)) if w[i] != c[i]]
            nrun = sum(1 for i in dpos if i - 1 not in set(dpos))
            if w == c:
                if dpos: err("diff_clean", rid)
            else:
                if not (2 <= len(dpos) <= 4): err("diff_range", rid)
                dc[len(dpos)] += 1; rc[nrun] += 1; diff_stats[(len(dpos), nrun)] += 1
            # replay forward and inverse
            v = list(c); u = list(w)
            ev = m.get("events", [])
            for e in ev:
                if e["type"] not in TYPES: err("type", rid)
                if e["start"] < 0 or e["end"] > len(c) or e["start"] >= e["end"]: err("span", rid)
                if c[e["start"]:e["end"]] != e["correct"]: err("span_correct", rid)
                if len(e["correct"]) != len(e["wrong"]) or e["correct"] == e["wrong"]: err("span_len", rid)
                v[e["start"]:e["end"]] = e["wrong"]
            if "".join(v) != w: err("replay_forward", rid)
            # inverse: apply correct back to wrong at same spans
            for e in ev: u[e["start"]:e["end"]] = e["correct"]
            if "".join(u) != c: err("replay_inverse", rid)
            cov = set()
            for e in ev: cov.update(range(e["start"], e["end"]))
            if set(dpos) != {i for i in cov if w[i] != c[i]}: err("diff_cover", rid)
            if m.get("diff") != dpos: err("meta_diff", rid)
            if m.get("diff_count") != len(dpos): err("meta_diffcount", rid)
            if m.get("run_count") != nrun: err("meta_runs", rid)
            if m.get("event_count") != len(ev): err("meta_ec", rid)
            if m.get("type_count") != len(set(e["type"] for e in ev)): err("meta_tc", rid)
            # combination from rule ids: if same rule repeats anywhere -> 重复
            rids = [e.get("rule_id") for e in ev]
            if not ev: exp = "正确"
            elif len(set(rids)) != len(rids): exp = "重复"
            elif len(ev) == 1: exp = "单事件"
            elif len(set(e["type"] for e in ev)) == 1: exp = "同类多错"
            elif len(set(e["type"] for e in ev)) == 2: exp = "两类混合"
            else: exp = "三类及以上混合"
            if m.get("combination") != exp: err("meta_comb", (rid, m.get("combination"), exp))
            comb[exp] += 1
            for e in ev: tchoice[e["type"]] += 1
            ec[len(ev)] += 1
            if nrun == 4:
                seen4 += 1
                # four dispersed = four separated diff positions; cannot be two double-char blocks
                if len(dpos) != 4 or len(ev) < 4: err("four_dispersed", rid)
            if m.get("audit_status") in (None, ""): err("audit_status", rid)
            all_docs[k].add(m.get("doc_id"))
            text_correct_set[c] += 1; text_wrong_set[w] += 1
            # protection re-detect from correct only (never trust generator labels)
            try:
                prots = P.detect(c)
                hits = [i for i in dpos if any(p["start"] <= i < p["end"] for p in prots)]
                if hits: err("protected_edit", rid)
                # stored protected spans need not equal; but any overlap between stored and edit is error
                stored = m.get("protected_spans", [])
                shits = [i for i in dpos if any(p["start"] <= i < p["end"] for p in stored)]
                if shits: err("protected_stored", rid)
            except Exception as e:
                err("protect_exc", str(e))

    # ---- duplicates / cross-set ----
    for t, c in text_correct_set.items():
        if c > 1: err("dup_correct", t[:40])
    for t, c in text_wrong_set.items():
        if c > 1: err("dup_wrong", t[:40])
    # cross-split exact overlap among input/target both directions
    for a in range(3):
        for b in range(a + 1, 3):
            A = rows[SPLITS[a]]; B = rows[SPLITS[b]]
            for x in A:
                xs = {x["text_wrong"], x["text_correct"]}
                for y in B:
                    ys = {y["text_wrong"], y["text_correct"]}
                    if xs & ys: err("cross_exact", (x["id"], y["id"]))
    for k in SPLITS:
        if all_docs[SPLITS[0]] & all_docs[SPLITS[1]]: err("doc_leak", "0-1")
    if all_docs["train"] & all_docs["validation"] or all_docs["train"] & all_docs["holdout"] or all_docs["validation"] & all_docs["holdout"]:
        err("doc_leak", "docs across splits")

    # ---- length buckets closed seven: must cover 10-80 exactly & sum=denominator ----
    bins = {f"{a}-{b}": sum(1 for x in lens if a <= x <= b) for a, b in BOUNDS}
    if sum(bins.values()) != len(lens): err("len_bins_sum", (sum(bins.values()), len(lens)))
    if max(lens) > 80 or min(lens) < 10: err("len_bounds", (min(lens), max(lens)))
    # every len is in exactly one bucket: by construction; but assert 80 present
    if bins.get("71-80", 0) == 0: err("no_80_bucket", bins)

    # ---- source chain ----
    docs = {}
    for f in ["documents_wiki.jsonl", "documents_web.jsonl"]:
        p = HERE / "03_collection" / f
        if p.exists():
            for d in load_jl(p): docs[d["doc_id"]] = d
    # check snapshot hash from actual file for used docs (cache)
    snaphash = {}
    for m in meta:
        d = docs.get(m.get("doc_id"))
        if not d: err("source_doc", m.get("doc_id")); continue
        if d.get("snapshot_sha256") != m.get("snapshot_sha256"): err("source_hash_field", m["id"])
        spath = HERE / d["snapshot_path"]
        if not spath.exists(): err("snapshot_missing", d["snapshot_path"]); continue
        if d["doc_id"] not in snaphash: snaphash[d["doc_id"]] = hashlib.sha256(spath.read_bytes()).hexdigest()
        if snaphash[d["doc_id"]] != m.get("snapshot_sha256"): err("snapshot_hash_actual", m["id"])
    # text occurrence check (load text_correct from rows; compare in parsed snapshot text, not raw JSON)
    import re as _re
    import lxml.html as _LH
    _sc = {}
    def _snap_text(d):
        if d["doc_id"] in _sc: return _sc[d["doc_id"]]
        p = HERE / d["snapshot_path"]
        if p.suffix == ".json":
            j = json.loads(p.read_text(encoding="utf-8", errors="ignore")); s = j.get("html") or j.get("extract") or ""
            txt = _LH.fromstring(s).text_content() if "<" in s else s
        else:
            _doc = _LH.fromstring(p.read_bytes())
            if d.get("kind") == "gongbao":
                txt = "\n".join(x.text_content() for x in _doc.xpath('//*[@id="UCAP-CONTENT"]//p'))
            else:
                txt = _doc.text_content()
        _sc[d["doc_id"]] = _re.sub(r"\s+", "", txt)
        return _sc[d["doc_id"]]
    id2text = {r["id"]: r["text_correct"] for k in SPLITS for r in rows[k]}
    for m in meta:
        d = docs.get(m.get("doc_id"))
        if d:
            tc = "".join(ch for ch in _snap_text(d) if "\u4e00" <= ch <= "\u9fff" or ch in "，、；。？！")
            if id2text[m["id"]] not in tc: err("text_not_in_snapshot", m["id"])
    srcshare = collections.Counter(m.get("source_id") for m in meta)
    n = len(meta)
    srcpct = {k: round(100 * v / n, 2) for k, v in srcshare.items()}
    # source share by unique original = same as rows denominator (one unique original per row)
    if round(sum(100 * v / n for v in srcshare.values()), 6) != 100: err("srcshare_sum", srcshare)

    # ---- stats ----
    # valid by split
    for k in SPLITS:
        rs = rows[k]; mm = [mid[x["id"]] for x in rs]
        ws = sum(1 for x in rs if x["text_wrong"] != x["text_correct"])
        cs = len(rs) - ws
        # unique original by text_correct
        uniq = len({x["text_correct"] for x in rs})
        print(k, "rows", len(rs), "wrong", ws, "clean", cs, "uniq", uniq, "doc", len(all_docs[k]))
    total_docs = len(set(m.get("doc_id") for m in meta))

    out = {
        "errors": errors, "warn": warns,
        "hard_error_count": len(errors),
        "n": total, "splits": {k: len(rows[k]) for k in SPLITS},
        "unique_correct_original": len(text_correct_set),
        "wrong_rows": sum(dc.values()), "correct_rows": ec[0], "event_total": sum(tchoice.values()),
        "diff_dist": dict(dc), "runs_dist": dict(rc), "event_count_dist": dict(ec),
        "type_share": {t: tchoice.get(t, 0) for t in ["homophone", "near", "shape", "ime", "word", "initial"]},
        "comb_dist": dict(comb), "len_bins": bins, "len_mean": round(sum(lens) / len(lens), 2),
        "documents": total_docs, "source_share": srcpct,
        "top_docs": collections.Counter(m.get("doc_id") for m in meta).most_common(5),
        "four_dispersed_rows": seen4,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False)[:2000])
    print("ERRORS", len(errors))
    if errors: print(errors[:30])
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
