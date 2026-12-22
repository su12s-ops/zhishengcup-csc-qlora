# -*- coding: utf-8 -*-
"""19_verify_release: 只读 19_release_partial_v1 的独立校验器（C2.1）。

用法: python 19_verify_release.py [release_dir]
写 release_dir/verification_report.json；exit 0 仅当 hard_error==0。
C2.1 修复点：bucket 用同一闭区间函数核对；audit_status 只认 c21 白名单；review 证据哈希必须与 ledger 一致；
protected 重识别必须用修复后的 06_protection（strict：POS 失败即报错）；只校验 partial 声明的 n。
"""
import collections
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"
REL = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "19_release_partial_v1"
OUT = REL / "verification_report.json"
SPLITS = ["train", "validation", "holdout"]
TYPES = {"homophone", "near", "shape", "ime", "word", "initial"}
BOUNDS = [(10, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 70), (71, 80)]
sys.path.insert(0, str(ROOT / "round3" / "C" / "packages"))
_s = importlib.util.spec_from_file_location("prot21_v", HERE / "06_protection.py")
P = importlib.util.module_from_spec(_s); _s.loader.exec_module(P)

errors = []


def err(tag, msg): errors.append({"tag": tag, "msg": str(msg)})


def load_jl(p): return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def sha(s): return hashlib.sha256(s.encode()).hexdigest()


def bucket_of(n):
    for a, b in BOUNDS:
        if a <= n <= b: return f"{a}-{b}"
    return None


def review_hash(r):
    payload = "|".join(str(x) for x in [r["id"], r["text_wrong_sha256"], r["text_correct_sha256"],
                                          r["blind_answer"], r["exact_match"], r["reference_ok"], r["input_needs_edit"],
                                          r["every_change_necessary"], r["alternative_reasonable"], r["error_real"],
                                          r["scope_ok"], r["label_ok"], r["round2_decision"], r["state"]])
    return hashlib.sha256(payload.encode()).hexdigest()


def main():
    man = json.loads((REL / "accepted_manifest.json").read_text(encoding="utf-8"))
    rows = {k: load_jl(REL / f"{k}.jsonl") for k in SPLITS}
    meta = load_jl(REL / "metadata.jsonl")
    mid = {m["id"]: m for m in meta}
    if len(mid) != len(meta): err("meta", "dup metadata id")
    total = sum(len(v) for v in rows.values())
    if total != man["n"]: err("count", (total, man["n"]))
    if not man.get("partial"): err("partial_flag", "expected partial true")
    if total + man.get("gap_to_1000", 0) != 1000: err("gap", "n+gap != 1000")
    for k in SPLITS:
        if len(rows[k]) != man["by_split"][k]: err("split_count", k)
    for fn, h in man["files"].items():
        if hashlib.sha256((REL / fn).read_bytes()).hexdigest() != h: err("manifest_hash", fn)
    ids = []
    for k in SPLITS:
        for r in rows[k]:
            ids.append(r["id"])
            if set(r.keys()) != {"id", "text_wrong", "text_correct"}: err("field", (k, r["id"], list(r.keys())))
    if len(ids) != len(set(ids)): err("id", "dup ids")
    if set(ids) != set(mid): err("id", "meta ids != row ids")

    ledger = {x["id"]: x for x in load_jl(HERE / "16_review_ledger.jsonl")}
    pt = set(json.loads((HERE / "07_protection_audit.json").read_text(encoding="utf-8"))["protected_true_ids"])
    lens = []
    for k in SPLITS:
        for r in rows[k]:
            i = r["id"]; w = r["text_wrong"]; c = r["text_correct"]; m = mid[i]
            if m.get("split") != k: err("meta_split", i)
            if not (10 <= len(c) <= 80): err("len_range", i)
            if len(w) != len(c):
                err("len_equal", i); continue
            if sha(c) != m.get("text_correct_sha256"): err("hash_correct", i)
            if sha(w) != m.get("text_wrong_sha256"): err("hash_wrong", i)
            if len(c) != m.get("len"): err("meta_len", i)
            if m.get("bucket") != bucket_of(len(c)): err("bucket", (i, m.get("bucket"), bucket_of(len(c))))
            if m.get("audit_status") != "c21_partial_v1_accepted": err("audit_status_whitelist", (i, m.get("audit_status")))
            lr = ledger.get(i)
            if not lr or lr["state"] != "accept_asis": err("ledger_state", i)
            if lr and m["c21_review"]["review_evidence_sha256"] != review_hash(lr): err("review_evidence", i)
            if i in pt: err("protected_true_accepted", i)
            dpos = [j for j in range(len(c)) if w[j] != c[j]]
            if w == c:
                if m["event_count"] != 0 or m["events"]: err("clean_events", i)
            else:
                if not (2 <= len(dpos) <= 4): err("diff_range", i)
                ev = m.get("events", [])
                v = list(c); u = list(w)
                for e in ev:
                    if e["type"] not in TYPES: err("type", i)
                    if c[e["start"]:e["end"]] != e["correct"]: err("span_correct", i)
                    if len(e["correct"]) != len(e["wrong"]): err("span_len", i)
                    v[e["start"]:e["end"]] = e["wrong"]
                if "".join(v) != w: err("replay_forward", i)
                for e in ev: u[e["start"]:e["end"]] = e["correct"]
                if "".join(u) != c: err("replay_inverse", i)
                cov = set()
                for e in ev: cov.update(range(e["start"], e["end"]))
                if set(dpos) != {x for x in cov if w[x] != c[x]}: err("diff_cover", i)
                if m.get("diff") != dpos or m.get("diff_count") != len(dpos): err("meta_diff", i)
                if m.get("run_count") != sum(1 for x in dpos if x - 1 not in set(dpos)): err("meta_runs", i)
                if m.get("event_count") != len(ev): err("meta_ec", i)
            try:
                sp = P.detect(c)
                if P.last_diagnostic().get("pos_ok") is not True: err("protect_pos", i)
                hits = [x for x in dpos if any(p["start"] <= x < p["end"] for p in sp)]
                # 仅 protected_true 才必须 0 hit；其它是普通词 POS 候选（07 已逐条判 false positive）
                if hits and i in pt: err("protected_edit", i)
            except Exception as e:  # noqa: BLE001
                err("protect_exc", (i, str(e)))
            lens.append(len(c))

    # 来源快照哈希（与 C2 采集文件对照）
    docs = {}
    for f in ["documents_wiki.jsonl", "documents_web.jsonl"]:
        p = C2 / "03_collection" / f
        if p.exists():
            for d in load_jl(p): docs[d["doc_id"]] = d
    snaphash = {}
    for m in meta:
        d = docs.get(m.get("doc_id"))
        if not d: err("source_doc", m.get("doc_id")); continue
        if d.get("snapshot_sha256") != m.get("snapshot_sha256"): err("source_hash_field", m["id"])
        sp = C2 / d["snapshot_path"]
        if not sp.exists(): err("snapshot_missing", d["snapshot_path"]); continue
        if d["doc_id"] not in snaphash: snaphash[d["doc_id"]] = hashlib.sha256(sp.read_bytes()).hexdigest()
        if snaphash[d["doc_id"]] != m.get("snapshot_sha256"): err("snapshot_hash_actual", m["id"])

    # 重复 / 文档
    ct = collections.Counter(r["text_correct"] for k in SPLITS for r in rows[k])
    wt = collections.Counter(r["text_wrong"] for k in SPLITS for r in rows[k])
    if any(v > 1 for v in ct.values()): err("dup_correct", "exact")
    if any(v > 1 for v in wt.values()): err("dup_wrong", "exact")
    for a in range(3):
        for b in range(a + 1, 3):
            sa = {x[k] for x in rows[SPLITS[a]] for k in ("text_wrong", "text_correct")}
            sb = {x[k] for x in rows[SPLITS[b]] for k in ("text_wrong", "text_correct")}
            if sa & sb: err("cross_exact", (SPLITS[a], SPLITS[b], len(sa & sb)))
    docs = {k: {mid[x["id"]]["doc_id"] for x in rows[k]} for k in SPLITS}
    for a in range(3):
        for b in range(a + 1, 3):
            if docs[SPLITS[a]] & docs[SPLITS[b]]: err("doc_leak", (SPLITS[a], SPLITS[b]))

    bins = {f"{a}-{b}": sum(1 for x in lens if a <= x <= b) for a, b in BOUNDS}
    if sum(bins.values()) != len(lens): err("len_bins_sum", (sum(bins.values()), len(lens)))

    out = {"errors": errors, "hard_error_count": len(errors), "n": total, "partial": True,
           "splits": {k: len(rows[k]) for k in SPLITS}, "len_bins": bins,
           "event_total": sum(len(m.get("events", [])) for m in meta),
           "type_share": dict(collections.Counter(e["type"] for m in meta for e in m.get("events", []))),
           "wrong_rows": sum(1 for x in ids if mid[x]["event_count"] > 0),
           "correct_rows": sum(1 for x in ids if mid[x]["event_count"] == 0)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n": total, "errors": len(errors), "bins": bins}, ensure_ascii=False))
    if errors: print(errors[:20])
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
