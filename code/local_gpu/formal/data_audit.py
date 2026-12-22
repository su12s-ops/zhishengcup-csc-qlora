"""Independent pre-result audit, cross-version duplicate/leak audit, and
candidate tables for the B vs C2.1.1 two-arm control.

This module never writes into source datasets or historical runs.  Its outputs
are JSON/CSV/JSONL files in a new work directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# This Windows/Python 3.11 installation showed native breakpoint exceptions
# under unrestricted scheduling in earlier local runs.  Keep analysis on the
# same last-four-logical-CPU affinity used by the verified local project.
try:
    import psutil
    _proc = psutil.Process()
    _proc.cpu_affinity(_proc.cpu_affinity()[-4:])
except Exception:
    pass


ROOT = Path(__file__).resolve().parents[2]
C_REL = ROOT / "data/versions/c2_1_1"
C_RUN = ROOT / "round3" / "C2_1_1" / "run_20261217_fix01"
B_DIR = ROOT / "data/versions/b_v2_0"
def split_path(name):
    return C_REL / "train.jsonl" if name == "train" else ROOT / f"data/{name}/c211_{name}.jsonl"


DEV = ROOT / "data/dev.jsonl"
TYPES = {"homophone", "near", "shape", "ime", "word", "initial"}
BUCKETS = [(10, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 70), (71, 80)]
THRESH = {"orig": 78, "mask": 82, "jac3": 0.48}
MASK_RE = re.compile(
    "市级以上|省级以上|县级以上|各级|[一二三四五六七八九十百千万]+|市场监督管理|行业主管|行政主管|主管|"
    "监督管理|行政管理|监督检查|监督工作|人民政府|管理部门|有关部门|相关部门|有关单位|生产经营单位|"
    "工作机构|经办机构|工作人员|从业人员|相关人员|申请人|当事人|经营者|保险公司|证券公司|金融机构|"
    "代理机构|评估机构|申请机构|服务机构|生产企业|管理机构|有关规定|相关规定|有关要求|法律法规|行政法规"
)
NUMBER_RE = re.compile(
    r"(?:[0-9０-９]+(?:[.．][0-9０-９]+)?|[零〇一二三四五六七八九十百千万亿两]+(?:分之[零〇一二三四五六七八九十百千万亿两]+)?)"
    r"(?:多|余|半)?(?:个百分点|平方米|立方米|百分之|千米|公里|公斤|千克|厘米|毫米|分钟|小时|个月|岁|年|月|日|天|元|分|米|吨|人|个|条|项|份|名|次|章|间|部|头|艘|门|种|级|所|位|%|％)?|"
    r"几(?:分钟|小时|个月|天|年|月|日|元|人|个|条|项|份|名|次|部|间|种)"
)
ORG_RE = re.compile(r"(?:国家|全国|中国|中央|中华人民共和国)[\u4e00-\u9fff]{0,20}?(?:委员会|管理总局|管理局|研究院|科学院|大学|银行|政府|协会|组织|平台|系统|共产党)")
MEMORIAL_RE = re.compile(r"[\u4e00-\u9fff]{2,8}纪念(?:馆|堂|公园)")
PLACE_CONTEXT_RE = re.compile(r"(?:位于|前往|抵达)([\u4e00-\u9fff]{2,6}?(?:省|市|县|镇|乡))")
PERSON_CONTEXT_RE = re.compile(r"(?:记者|教授|博士|作者|市长|院长)([\u4e00-\u9fff]{2,4}?)(?=表示|指出|认为|说|来到)")


def jl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(Path(path).read_bytes())


def sha_text(s: str) -> str:
    return sha_bytes(s.encode("utf-8"))


def canonical_obj(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path: Path, obj: Any):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def bucket(length: int) -> str:
    for a, b in BUCKETS:
        if a <= length <= b:
            return f"{a}-{b}"
    return "out-of-range"


def common_char(ch: str) -> bool:
    """Self-imposed conservative GB2312 level-1 change-character gate,
    identical to C2.1.1's export rule; not an official rare-character list."""
    try:
        b = ch.encode("gb2312")
        return len(b) == 2 and b"\xb0\xa1" <= b <= b"\xd7\xf9"
    except UnicodeEncodeError:
        return False


def norm_text(t: str) -> str:
    return re.sub("[^一-龥a-z0-9]", "", unicodedata.normalize("NFKC", t).lower())


def template_key(t: str) -> str:
    return MASK_RE.sub("@", norm_text(t))


def _occurrences(text: str, word: str, kind: str, source: str):
    out = []
    start = text.find(word)
    while start >= 0:
        out.append({"start": start, "end": start + len(word), "text": word, "kind": kind, "source": source})
        start = text.find(word, start + 1)
    return out


class Protection:
    """Read-only implementation of the accepted C2.1.1 entity/number detectors."""

    def __init__(self, decisions_path: Path):
        self.path = Path(decisions_path)
        self.cfg = json.loads(self.path.read_text("utf-8"))
        self.sha256 = sha_file(self.path)

    def detect(self, text: str) -> list[dict[str, Any]]:
        cfg, spans = self.cfg, []
        for kind, names in cfg["entities"].items():
            for name in names:
                spans.extend(_occurrences(text, name, kind, "curated_entity"))
        for cases in cfg.get("context_entities", {}).values():
            for case in cases:
                if case["context"] in text:
                    spans.extend(_occurrences(text, case["text"], case["kind"], "context_review"))
        for pattern, kind in [(PLACE_CONTEXT_RE, "place_candidate"), (PERSON_CONTEXT_RE, "person_candidate")]:
            for m in pattern.finditer(text):
                a, b = m.span(1)
                if any(p["start"] <= a and p["end"] >= b for p in spans):
                    continue
                spans.append({"start": a, "end": b, "text": text[a:b], "kind": kind, "source": "unresolved_pattern"})
        for pattern, kind in [(ORG_RE, "organization_candidate"), (MEMORIAL_RE, "memorial_candidate")]:
            for m in pattern.finditer(text):
                if any(p["end"] == m.end() and p["source"] == "curated_entity" for p in spans):
                    continue
                if m.group() in cfg.get("common_pattern_exceptions", []):
                    continue
                spans.append({"start": m.start(), "end": m.end(), "text": m.group(), "kind": kind, "source": "unresolved_pattern"})
        return sorted(spans, key=lambda x: (x["start"], x["end"], x["kind"], x["source"]))

    def numeric_spans(self, text: str, entity_spans=None):
        spans = []
        for m in NUMBER_RE.finditer(text):
            s = m.group()
            a, b = m.span()
            if any(p["start"] <= a and p["end"] >= b and p["source"] != "unresolved_pattern" for p in (entity_spans or [])):
                continue
            if s == "十分" and not text[b:].startswith("之"):
                continue
            if s == "零" and text[max(0, a - 3):b] == "化整为零":
                continue
            if s == "零" and text[b:b + 1] in "散星售件工钱碎":
                continue
            if s == "一" and text[b:b + 1] in "度下方":
                continue
            if s in {"万", "一"} and "万一" in text[max(0, a - 1):b + 1]:
                continue
            if s in {"一", "万", "千", "亿", "两", "十", "百", "零", "三", "四", "五", "六", "七", "八", "九", "二"}:
                if b < len(text) and text[b] in "般旦起直致定样切边心共经再生":
                    continue
                if a > 0 and text[a - 1] in "统唯合进逐任不同":
                    continue
                if s == "两" and b < len(text) and text[b] in "院岸端":
                    continue
            spans.append({"start": a, "end": b, "text": s, "kind": "number_or_unit", "source": "numeric_context"})
        return spans

    @staticmethod
    def changed_hits(row: dict[str, Any], spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
        c, w = row["text_correct"], row["text_wrong"]
        if len(c) != len(w):
            return [{"error": "unequal_length"}]
        diff = {i for i, (a, b) in enumerate(zip(c, w)) if a != b}
        return [
            dict(p, changed_positions=sorted(diff.intersection(range(p["start"], p["end"]))))
            for p in spans if diff.intersection(range(p["start"], p["end"]))
        ]


def structural_errors(row: dict[str, Any], events: list[dict[str, Any]], char_diff_field, event_count_field,
                      type_field: str = "type") -> tuple[list[str], list[int]]:
    errors = []
    c, w = row["text_correct"], row["text_wrong"]
    if not isinstance(c, str) or not isinstance(w, str) or not c or not w:
        return ["empty_or_type"], []
    if len(c) != len(w):
        return ["unequal_length"], []
    if not (10 <= len(c) <= 80):
        errors.append("length_range")
    diff = [i for i in range(len(c)) if c[i] != w[i]]
    if c == w:
        if events or event_count_field != 0:
            errors.append("clean_events")
        if char_diff_field != 0:
            errors.append("clean_char_diff")
        if events:
            errors.append("event_overlap")
        return sorted(set(errors)), diff
    if not (2 <= len(diff) <= 4):
        errors.append("actual_diff_outside_2_4")
    if event_count_field != len(events):
        errors.append("event_count")
    if char_diff_field != len(diff):
        errors.append("char_diff_metadata")
    used = set()
    forward, inverse = list(c), list(w)
    for e in events:
        a, b = e.get("start"), e.get("end")
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(c):
            errors.append("event_bounds")
            continue
        if used.intersection(range(a, b)):
            errors.append("event_overlap")
        used.update(range(a, b))
        et = e.get(type_field, e.get("error_type"))
        if et not in TYPES:
            errors.append("event_type")
        if c[a:b] != e.get("correct") or w[a:b] != e.get("wrong"):
            errors.append("event_text")
        if len(e.get("correct", "")) != len(e.get("wrong", "")):
            errors.append("event_length")
        forward[a:b] = e.get("wrong", "")
        inverse[a:b] = e.get("correct", "")
    if "".join(forward) != w or "".join(inverse) != c:
        errors.append("event_replay")
    if not set(diff).issubset(used):
        errors.append("diff_not_covered_by_events")
    if any(not common_char(c[i]) or not common_char(w[i]) for i in diff):
        errors.append("changed_char_outside_gb2312_level1")
    return sorted(set(errors)), diff


def audit_c211(prot: Protection):
    """Verify release, hashes, accepted ledger and common row criteria."""
    issues = []
    manifest = json.loads((C_RUN / "release/accepted_manifest.json").read_text("utf-8"))
    sha_checks = {}
    for name, expected in manifest["files"].items():
        got = sha_file(split_path(Path(name).stem) if name in ("holdout.jsonl","validation.jsonl") else C_REL / name)
        sha_checks[f"release/{name}"] = (got == expected, got)
        if got != expected:
            issues.append(f"release hash mismatch: {name}")
    ledger_path = C_RUN / "16_review_ledger.jsonl"
    orig_ledger_path = C_RUN / "inputs" / "original_review_ledger.jsonl"
    decisions_path = C_RUN / "05_audit_decisions.json"
    for label, path, expected in [
        ("review_ledger", ledger_path, manifest["audit_ledger_sha256"]),
        ("original_ledger", orig_ledger_path, manifest["original_ledger_sha256"]),
        ("decisions", decisions_path, manifest["decisions_sha256"]),
    ]:
        got = sha_file(path)
        sha_checks[label] = (got == expected, got)
        if got != expected:
            issues.append(f"hash mismatch {label}")
    ledger = jl(ledger_path)
    ledger_by_id = {r["id"]: r for r in ledger}
    ledger_hash_ok = 0
    decisions_sha = manifest["decisions_sha256"]
    for r in ledger:
        obj = {k: v for k, v in r.items() if k != "audit_sha256"}
        if r.get("audit_sha256") == sha_text(canonical_obj(obj)) and r.get("decisions_sha256") == decisions_sha:
            ledger_hash_ok += 1
        else:
            issues.append(f"audit hash invalid {r.get('id')}")
    if len(ledger) != 1000 or ledger_hash_ok != 1000:
        issues.append(f"ledger hash coverage {ledger_hash_ok}/1000")
    accepted_ids = {r["id"] for r in ledger if r.get("state") == "accept_asis"}
    meta = jl(C_REL / "metadata.jsonl")
    meta_by_id = {r["id"]: r for r in meta}
    if set(meta_by_id) != accepted_ids or len(meta) != 590:
        issues.append("release metadata coverage")
    release_rows = {s: jl(split_path(s)) for s in ("train", "validation", "holdout")}
    all_release_ids = {r["id"] for rows in release_rows.values() for r in rows}
    if all_release_ids != accepted_ids or len(all_release_ids) != 590:
        issues.append("release is not exactly ledger accepted set")
    orig_by_id = {r["id"]: r for r in jl(orig_ledger_path)}
    orig_binding_bad = 0
    for r in ledger:
        o = orig_by_id.get(r["id"])
        if o is None:
            orig_binding_bad += 1
            continue
        if o.get("review_evidence_sha256") != r.get("original_review_sha256"):
            orig_binding_bad += 1
        if canonical_obj(o) != canonical_obj({k: v for k, v in o.items()}) or sha_text(canonical_obj(o)) != r.get("original_record_sha256"):
            # The historical implementation hashed original record before adding some fields;
            # exact original record hash is checked in its frozen audit, so only record mismatch here.
            orig_binding_bad += 1
    if orig_binding_bad:
        issues.append(f"original ledger bindings mismatch {orig_binding_bad}")

    row_audit = []
    reason_counts = Counter()
    for split, rows in release_rows.items():
        for ri, r in enumerate(rows):
            m = meta_by_id.get(r["id"], {})
            lr = ledger_by_id.get(r["id"], {})
            reasons = []
            if lr.get("state") != "accept_asis":
                reasons.append("not_accept_asis")
            if split != "train":
                # Reserve eval rows untouched; still record structural integrity.
                pass
            if lr.get("text_wrong") != r["text_wrong"] or lr.get("text_correct") != r["text_correct"]:
                reasons.append("ledger_text_binding")
            if (m.get("text_correct_sha256") != sha_text(r["text_correct"])
                    or m.get("text_wrong_sha256") != sha_text(r["text_wrong"])
                    or m.get("text_wrong") is not None):
                if m.get("text_correct_sha256") != sha_text(r["text_correct"]) or m.get("text_wrong_sha256") != sha_text(r["text_wrong"]):
                    reasons.append("metadata_text_hash")
            events = m.get("events", [])
            serr, diff = structural_errors(r, events, m.get("diff_count"), m.get("event_count"), "type")
            reasons.extend(serr)
            if m.get("diff") != diff:
                reasons.append("metadata_diff_positions")
            if m.get("len") != len(r["text_correct"]) or m.get("bucket") != bucket(len(r["text_correct"])):
                reasons.append("metadata_len_bucket")
            if m.get("event_count") != len(events):
                reasons.append("metadata_event_count")
            if m.get("audit_sha256") != lr.get("audit_sha256") or m.get("audit_status") != "c211_accepted":
                reasons.append("metadata_audit_binding")
            spans = prot.detect(r["text_correct"])
            hits = Protection.changed_hits(r, spans)
            nh = Protection.changed_hits(r, prot.numeric_spans(r["text_correct"], spans))
            if hits or nh:
                reasons.append("entity_or_numeric_hit")
            if hits != lr.get("protected_hits") or nh != lr.get("numeric_hits"):
                reasons.append("ledger_protection_recheck_mismatch")
            if lr.get("protected_true") is not False or lr.get("scope_ok") is not True:
                reasons.append("ledger_boolean_not_clean")
            # C accepted rows should have no structural issue; still gate on them.
            eligible = not reasons
            types = sorted({e.get("type") for e in events})
            row_audit.append({
                "origin_set": "Ctrain" if split == "train" else ("Cvalidation" if split == "validation" else "Choldout"),
                "split": split, "row_index": ri, "id": r["id"], "original_id": r["id"], "group_id": r["id"],
                "source_id": m.get("source_id"), "doc_id": m.get("doc_id"), "url": m.get("url"),
                "doc_key": f"{m.get('source_id')}::{m.get('doc_id')}",
                "len": len(r["text_correct"]), "bucket": bucket(len(r["text_correct"])),
                "is_error": int(r["text_wrong"] != r["text_correct"]), "actual_changed": len(diff),
                "event_count": len(events), "types": types,
                "row_audit_eligible": eligible, "row_reasons": sorted(set(reasons)),
                "audit_status": lr.get("state"), "review_method": "historical AI/program C2.1.1 ledger (not new human review)",
                "text_correct_sha256": sha_text(r["text_correct"]), "text_wrong_sha256": sha_text(r["text_wrong"]),
                "row_sha256": sha_file(split_path(split)),
                "line_no": ri + 1,
            })
            for x in set(reasons):
                reason_counts[x] += 1
    summary = {
        "set": "C2.1.1", "scope": "only original train/validation/holdout release; accepted ledger subset",
        "raw_counts": {s: len(v) for s, v in release_rows.items()},
        "ledger_states": dict(Counter(r.get("state") for r in ledger)),
        "release_total": len(all_release_ids), "ledger_entries": len(ledger), "ledger_hash_ok": ledger_hash_ok,
        "sha_checks": {k: {"pass": v[0], "actual": v[1]} for k, v in sha_checks.items()},
        "issues": issues, "row_reason_counts": dict(reason_counts),
        "audit_method": "Read-only re-verification of hashes, accepted states, event replay, metadata and protection re-scan. Historical reviews were AI/program; no new human review is claimed.",
    }
    return {"summary": summary, "rows": row_audit}


def audit_b(prot: Protection, decisions: dict[str, Any]):
    """Audit B original training rows against the same executable gates."""
    sa_rows = jl(ROOT / "round2/B/source_audit.jsonl")
    sa_by_id = {r["id"]: r for r in sa_rows}
    sources = list(csv.DictReader(io.StringIO((ROOT / "round2/B/sources.csv").read_text("utf-8-sig"))))
    src_by_id = {r["source_id"]: r for r in sources}
    train_rows = jl(B_DIR / "train.jsonl")
    raw_cache: dict[str, Any] = {}
    line_cache: dict[str, list[str]] = {}
    ambiguous = {frozenset(p) for p in decisions.get("ambiguous_lexical_pairs", [])}
    rows_out = []
    reason_counts = Counter()
    raw_ok = raw_bad = 0
    for ri, r in enumerate(train_rows):
        reasons = []
        c, w = r["text_correct"], r["text_wrong"]
        required = {"id", "original_id", "source_id", "domain", "split", "version", "seed", "review_status",
                    "method", "text_wrong", "text_correct", "events", "event_count", "char_diff", "error_types"}
        if set(r) != required:
            reasons.append("schema_fields")
        if r.get("split") != "train" or r.get("version") != "v2.0" or r.get("review_status") != "AUTO_PASS":
            reasons.append("split_version_review_status")
        sa = sa_by_id.get(r["original_id"])
        if sa is None:
            reasons.append("source_audit_missing")
        else:
            if sa.get("source_id") != r["source_id"] or sa.get("domain") != r["domain"] or sa.get("split") != "train" or sa.get("status") != "AUTO_PASS":
                reasons.append("source_audit_field_binding")
            if sa.get("text") != c:
                reasons.append("source_audit_text_binding")
        src = src_by_id.get(r["source_id"])
        if src is None:
            reasons.append("sources_csv_missing")
        events = r.get("events", [])
        serr, diff = structural_errors(r, events, r.get("char_diff"), r.get("event_count"), "error_type")
        reasons.extend(serr)
        if "error_types" in r and set(r["error_types"]) != {e.get("error_type") for e in events}:
            reasons.append("error_types_field")
        if c == w:
            if r.get("method") != "identity":
                reasons.append("clean_method")
        else:
            if r.get("method") != "anchor":
                reasons.append("anchor_method")
        # Ambiguous lexical pairs are a self-imposed conservative semantic gate.
        if any(frozenset((e.get("correct"), e.get("wrong"))) in ambiguous for e in events):
            reasons.append("ambiguous_lexical_pair")
        # Verify original provenance down to raw paragraph/line bindings.
        if sa is not None and src is not None:
            try:
                if r["source_id"].startswith("G"):
                    if r["source_id"] not in raw_cache:
                        raw_cache[r["source_id"]] = json.loads((ROOT / "round2" / "raw" / f"{r['source_id']}.json").read_text("utf-8"))
                    d = raw_cache[r["source_id"]]
                    if d.get("source_id") != r["source_id"] or d.get("url") != src.get("url") or d.get("html_sha256") != src.get("html_sha256"):
                        reasons.append("raw_source_registration_mismatch")
                    m = [p for p in d.get("paragraphs", []) if p.get("p") == sa.get("line") and sa["text"] in p.get("text", "")]
                    if not m:
                        reasons.append("raw_paragraph_binding")
                    raw_ok += bool(m); raw_bad += int(not m)
                elif r["source_id"] == "ORIG1":
                    fname = sa.get("file")
                    if not fname or not (ROOT / "data" / "raw" / fname).is_file():
                        reasons.append("orig1_file_missing")
                    else:
                        lines = line_cache.setdefault(fname, (ROOT / "data" / "raw" / fname).read_text("utf-8-sig").splitlines())
                        ln = sa.get("line")
                        good = isinstance(ln, int) and 1 <= ln <= len(lines) and sa["text"] in lines[ln - 1]
                        raw_ok += bool(good); raw_bad += int(not good)
                        if not good:
                            reasons.append("orig1_line_binding")
                elif r["source_id"] == "ORIG2":
                    fname = "original.txt"
                    lines = line_cache.setdefault(fname, (ROOT / "round2" / "raw" / fname).read_text("utf-8-sig").splitlines())
                    ln = sa.get("line")
                    good = isinstance(ln, int) and 1 <= ln <= len(lines) and sa["text"] in lines[ln - 1]
                    raw_ok += bool(good); raw_bad += int(not good)
                    if not good:
                        reasons.append("orig2_line_binding")
                else:
                    reasons.append("unknown_source_family")
            except Exception as exc:
                reasons.append(f"raw_provenance_exception:{type(exc).__name__}")
        spans = prot.detect(c)
        hits = Protection.changed_hits(r, spans)
        nh = Protection.changed_hits(r, prot.numeric_spans(c, spans))
        if hits:
            reasons.append("entity_or_candidate_name_hit")
        if nh:
            reasons.append("numeric_or_unit_hit")
        has_unresolved = any(h.get("source") == "unresolved_pattern" for h in hits)
        eligible = not reasons
        rows_out.append({
            "origin_set": "Btrain", "split": "train", "row_index": ri, "id": r["id"], "original_id": r["original_id"],
            "group_id": r["original_id"], "source_id": r["source_id"], "doc_id": r["source_id"],
            "url": src.get("url") if src else None, "doc_key": f"B::{r['source_id']}",
            "len": len(c), "bucket": bucket(len(c)), "is_error": int(c != w), "actual_changed": len(diff),
            "event_count": len(events), "types": sorted({e.get("error_type") for e in events}),
            "row_audit_eligible": eligible, "row_reasons": sorted(set(reasons)),
            "entity_hits": hits, "numeric_hits": nh, "unresolved_name_candidate": has_unresolved,
            "audit_status": "AUTO_PASS (machine only; not human)", "review_method": "B v2.0 AUTO_PASS machine gate; no human review claimed",
            "text_correct_sha256": sha_text(c), "text_wrong_sha256": sha_text(w),
            "row_sha256": sha_file(B_DIR / "train.jsonl"), "line_no": ri + 1,
        })
        for x in set(reasons):
            reason_counts[x] += 1
    reviews = jl(ROOT / "round2/B/reviews.jsonl")
    summary = {
        "set": "B v2.0", "scope": "only round2/B/train.jsonl original training rows",
        "raw_rows": len(train_rows), "independent_originals": len({r["original_id"] for r in train_rows}),
        "raw_clean_rows": sum(r["text_correct"] == r["text_wrong"] for r in train_rows),
        "raw_error_rows": sum(r["text_correct"] != r["text_wrong"] for r in train_rows),
        "source_ids": dict(Counter(r["source_id"] for r in train_rows)),
        "review_status": dict(Counter(r["review_status"] for r in train_rows)),
        "method": dict(Counter(r["method"] for r in train_rows)),
        "reviews_file_entries": len(reviews), "reviews_manual_true": sum(bool(r.get("manual")) for r in reviews),
        "reviews_manual_false": sum(not bool(r.get("manual")) for r in reviews),
        "raw_line_bindings_ok": raw_ok, "raw_line_bindings_bad": raw_bad,
        "row_reason_counts": dict(reason_counts),
        "row_eligible_rows": sum(r["row_audit_eligible"] for r in rows_out),
        "row_eligible_originals": len({r["original_id"] for r in rows_out if r["row_audit_eligible"]}),
        "entity_hit_rows": sum(bool(r["entity_hits"]) for r in rows_out),
        "entity_hit_originals": len({r["original_id"] for r in rows_out if r["entity_hits"]}),
        "numeric_hit_rows": sum(bool(r["numeric_hits"]) for r in rows_out),
        "audit_method": "Independent executable gates + raw paragraph/line binding recheck + accepted entity/number detectors; B labels themselves came from machine AUTO_PASS, not human signoff.",
    }
    return {"summary": summary, "rows": rows_out}


def _prepare(s: str, alphabet: dict[str, int]):
    masks: dict[str, int] = {}
    unique_bits = 0
    for i, ch in enumerate(s):
        masks[ch] = masks.get(ch, 0) | (1 << i)
        unique_bits |= 1 << alphabet.setdefault(ch, len(alphabet))
    return s, masks, unique_bits, len(s) - len(masks)


def _indel_score(prep_a, prep_b, cutoff: int = 0) -> float:
    seq_a, masks_a, uniq_a, extra_a = prep_a
    seq_b, masks_b, uniq_b, extra_b = prep_b
    total = len(seq_a) + len(seq_b)
    if not total:
        return 100.0
    upper = min(len(seq_a), len(seq_b), (uniq_a & uniq_b).bit_count() + min(extra_a, extra_b))
    if 200 * upper < cutoff * total:
        return 0.0
    if len(seq_a) > len(seq_b):
        seq_a, seq_b, masks_b = seq_b, seq_a, masks_a
    state = 0
    for ch in seq_a:
        x = masks_b.get(ch, 0) | state
        state = x & ~(x - ((state << 1) | 1))
    score = 200 * state.bit_count() / total
    return score if score >= cutoff else 0.0


def _tri_bits(s: str, vocab: dict[str, int]) -> int:
    value = 0
    for k in range(len(s) - 2):
        value |= 1 << vocab.setdefault(s[k:k + 3], len(vocab))
    return value


def dedup_audit(all_rows: dict[str, list[dict[str, Any]]], decisions: dict[str, Any]):
    """Exact, normalized, three-threshold near-dup, original, document and template census."""
    # Groups used for leakage-relevant and cross-version comparisons.
    group_specs = {
        "Ctrain": all_rows["Ctrain"], "Btrain": all_rows["Btrain"],
        "Cvalidation": all_rows["Cvalidation"], "Choldout": all_rows["Choldout"],
        "Bvalidation": all_rows["Bvalidation"], "Bholdout": all_rows["Bholdout"], "Bclean": all_rows["Bclean"],
        "dev": all_rows["dev"],
    }
    raw_sets = {k: v for k, v in group_specs.items()}
    raw_sets["Ecommon"] = all_rows["Cvalidation"] + all_rows["Choldout"] + all_rows["dev"]
    raw_sets["Beval"] = all_rows["Bvalidation"] + all_rows["Bholdout"] + all_rows["Bclean"]
    meta: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for g in ("Ctrain", "Btrain", "Ecommon", "Beval"):
        mm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in raw_sets[g]:
            for fld in ("text_correct", "text_wrong"):
                if not any(x["id"] == r["id"] and x["field"] == fld for x in mm[r[fld]]):
                    mm[r[fld]].append({"id": r["id"], "original_id": r.get("original_id", r["id"]), "field": fld})
        meta[g] = mm
    alphabet: dict[str, int] = {}
    states: dict[str, list[tuple]] = {}
    for g in meta:
        arr = []
        for txt in sorted(meta[g], key=lambda x: (len(x), x)):
            n = norm_text(txt)
            msk = MASK_RE.sub("@", n)
            arr.append((txt, n, msk, _prepare(n, alphabet), _prepare(msk, alphabet)))
        states[g] = arr
    vocab: dict[str, int] = {}
    for g, arr in states.items():
        states[g] = [(txt, n, msk, pn, pm, _tri_bits(n, vocab)) for txt, n, msk, pn, pm in arr]

    def near(ga, gb):
        hits = []
        A, B = states[ga], states[gb]
        same = ga == gb
        for i, ra in enumerate(A):
            txt, n, msk, pn, pm, ba = ra
            for j in range(i + 1 if same else 0, len(B)):
                txt2, n2, msk2, pn2, pm2, bb = B[j]
                if same and meta[ga][txt][0]["original_id"] == meta[gb][txt2][0]["original_id"]:
                    continue
                la, lb = len(n), len(n2)
                lma, lmb = len(msk), len(msk2)
                # Necessary length filters for the three unchanged independent thresholds.
                # Masking can shorten one side much more than the other, so the mask
                # threshold gets its own lower-bound check; it is never made to depend
                # on the Jaccard or original-Indel trigger.
                if not (
                    200 * min(la, lb) >= 78 * (la + lb)
                    or 200 * min(lma, lmb) >= 82 * (lma + lmb)
                    or (min(la, lb) - 2) >= 0.48 * max(1, max(la - 2, lb - 2))
                ):
                    continue
                if not (isinstance(pn, tuple) and len(pn) == 4 and isinstance(pm, tuple) and len(pm) == 4):
                    raise RuntimeError(f"invalid prepared state near {ga}/{gb} {i}/{j}: {type(pn)} {type(pm)}")
                o = _indel_score(pn, pn2, 78)
                mm = _indel_score(pm, pm2, 82)
                union = (ba | bb).bit_count()
                jac = (ba & bb).bit_count() / max(1, union)
                ts = [k for k, yes in [("orig", o >= 78), ("mask", mm >= 82), ("jac3", jac >= 0.48)] if yes]
                if ts:
                    if txt == txt2 or norm_text(txt) == norm_text(txt2):
                        continue  # counted in exact/normalized, not near-only
                    hits.append({
                        "group_a": ga, "group_b": gb, "a": txt, "b": txt2,
                        "a_occurrences": meta[ga][txt], "b_occurrences": meta[gb][txt2],
                        "orig": o, "mask": mm, "jac3": jac, "triggers": ts,
                        "normalized_length_a": len(n), "normalized_length_b": len(n2),
                    })
        return hits

    pair_specs = [
        ("Ctrain", "Ctrain"), ("Btrain", "Btrain"), ("Ctrain", "Btrain"),
        ("Ctrain", "Ecommon"), ("Btrain", "Ecommon"), ("Ctrain", "Beval"), ("Btrain", "Beval"),
        ("Ecommon", "Ecommon"),
    ]
    near_results = {}
    for ga, gb in pair_specs:
        near_results[f"{ga}__vs__{gb}"] = near(ga, gb)

    exact_norm = {}
    for ga, gb in pair_specs:
        if ga not in meta or gb not in meta:
            continue
        if ga == gb:
            nm: dict[str, list[str]] = defaultdict(list)
            for s in meta[ga]:
                nm[norm_text(s)].append(s)
            coll = [{"normalized": k, "raw_surfaces": v} for k, v in nm.items() if len(v) > 1]
            # Raw duplicates across different ids (same surface with multiple ids) are exposed
            # in meta; same original variants are legitimate, not a normalized collision.
            dup_surface = [{"text": s, "occurrences": occ} for s, occ in meta[ga].items() if len({x["id"] for x in occ}) > 1]
            exact_norm[f"{ga}__vs__{gb}"] = {"normalized_multi_surface": coll, "same_surface_multiple_rows": dup_surface}
        else:
            ex = [{"text": s, "a_occurrences": meta[ga][s], "b_occurrences": meta[gb][s]} for s in sorted(set(meta[ga]) & set(meta[gb]))]
            ng_a: dict[str, list[str]] = defaultdict(list)
            for s in meta[ga]:
                ng_a[norm_text(s)].append(s)
            nr = []
            for s2 in sorted(meta[gb]):
                c2 = norm_text(s2)
                if c2 in ng_a:
                    nr.append({"normalized": c2, "a_surfaces": ng_a[c2], "b_surface": s2,
                               "a_occurrences": [meta[ga][x] for x in ng_a[c2]], "b_occurrences": meta[gb][s2]})
            exact_norm[f"{ga}__vs__{gb}"] = {"exact_surfaces": ex, "normalized_hits": nr}

    # Same correct-original intersections and per-pool multiplicity.
    original_checks = {}
    for ga, gb in [("Ctrain", "Btrain"), ("Ctrain", "Ecommon"), ("Btrain", "Ecommon"),
                   ("Ctrain", "Beval"), ("Btrain", "Beval"), ("Ecommon", "Ecommon")]:
        if ga == gb:
            ct = Counter(r["text_correct"] for r in raw_sets[ga])
            original_checks[f"{ga}__vs__{gb}"] = {
                "rows": len(raw_sets[ga]), "unique_correct_originals": len(ct),
                "multiplicity_histogram": {str(k): v for k, v in sorted(Counter(ct.values()).items())},
            }
            continue
        ca = {r["text_correct"] for r in raw_sets[ga]}
        cb = {r["text_correct"] for r in raw_sets[gb]}
        inter = sorted(ca & cb)
        original_checks[f"{ga}__vs__{gb}"] = {
            "intersection_originals": len(inter),
            "examples": [{"text": x, "a_ids": [r["id"] for r in raw_sets[ga] if r["text_correct"] == x][:10],
                          "b_ids": [r["id"] for r in raw_sets[gb] if r["text_correct"] == x][:10]} for x in inter[:10]],
        }

    # Template-key equality (numbers/masked administrative terms) and prefix6 concentration proxies.
    templates = {}
    for g, rows in raw_sets.items():
        if g not in ("Ctrain", "Btrain", "Ecommon", "Beval"):
            continue
        keys = defaultdict(list)
        pref = Counter()
        for r in rows:
            for fld in ("text_correct", "text_wrong"):
                s = r[fld]
                keys[template_key(s)].append({"id": r["id"], "field": fld})
                pref[norm_text(s)[:6]] += 1
        templates[g] = {
            "unique_template_keys": len(keys),
            "max_rows_same_template_key": max((len({x['id'] for x in v}) for v in keys.values()), default=0),
            "top_template_groups": [{"key": k[:100], "rows": len(v), "examples": v[:4]} for k, v in sorted(keys.items(), key=lambda kv: -len(kv[1]))[:5]],
            "top_prefix6": pref.most_common(10),
        }
    template_cross = {}
    for ga, gb in [("Ctrain", "Btrain"), ("Ctrain", "Ecommon"), ("Btrain", "Ecommon")]:
        ka = defaultdict(list)
        for r in raw_sets[ga]:
            for fld in ("text_correct", "text_wrong"):
                ka[template_key(r[fld])].append({"id": r["id"], "field": fld})
        hits = []
        for r in raw_sets[gb]:
            for fld in ("text_correct", "text_wrong"):
                k = template_key(r[fld])
                if k in ka:
                    hits.append({"b_id": r["id"], "b_field": fld, "a_occurrences": ka[k][:10]})
        template_cross[f"{ga}__vs__{gb}"] = hits

    # Document/source URL conflicts.
    c_meta = jl(C_REL / "metadata.jsonl")
    b_sources = list(csv.DictReader(io.StringIO((ROOT / "round2/B/sources.csv").read_text("utf-8-sig"))))
    b_url_to_src = {r["url"]: r["source_id"] for r in b_sources if r["url"].startswith("http")}
    c_by_url = defaultdict(list)
    c_by_doc = defaultdict(list)
    for r in c_meta:
        c_by_url[r["url"]].append(r)
        c_by_doc[r["doc_id"]].append(r)
    doc_url_overlaps = []
    for url, sid in b_url_to_src.items():
        if url in c_by_url:
            doc_url_overlaps.append({
                "url": url, "b_source_id": sid,
                "c_docs": sorted({r["doc_id"] for r in c_by_url[url]}),
                "c_rows": [{"id": r["id"], "split": r["split"], "doc_id": r["doc_id"]} for r in c_by_url[url]],
                "b_rows_by_split": {s: len([r for r in raw_sets[s] if r["source_id"] == sid]) for s in ("Btrain", "Bvalidation", "Bholdout", "Bclean")},
                "b_train_ids": [r["id"] for r in raw_sets["Btrain"] if r["source_id"] == sid],
                "b_train_original_ids": sorted({r["original_id"] for r in raw_sets["Btrain"] if r["source_id"] == sid}),
            })
    doc_summary = {
        "C_docs_by_split": {s: len({r["doc_id"] for r in c_meta if r["split"] == s}) for s in ("train", "validation", "holdout")},
        "C_docs_overlapping_between_splits": {
            f"{a}__{b}": len({r["doc_id"] for r in c_meta if r["split"] == a} & {r["doc_id"] for r in c_meta if r["split"] == b})
            for a, b in [("train", "validation"), ("train", "holdout"), ("validation", "holdout")]},
        "B_G_sources_are_documents": True,
        "B_ORIG1_ORIG2_have_no_article_document_key": True,
        "B_original_sources_note": "ORIG1/ORIG2 are legacy AI-written sentence pools; no per-article URL/document key exists. For group exclusion they are conservatively handled as original-group/source-pool units; no claim of URL-level coverage for them.",
        "url_overlaps": doc_url_overlaps,
        "C_dev_has_no_document_metadata": True,
        "unresolved_b_document_overlap_possible": ["ORIG1", "ORIG2", "dev (no docs)"],
    }
    return {
        "thresholds": THRESH,
        "implementation": "pure-Python bit-parallel exact LCS (200*LCS/(len_a+len_b)); norm=NFKC lower alnum+Han; mask=MASK_RE on norm; character 3-gram Jaccard; three independent trigger rules; same-original variants skipped in near-only census",
        "near_results": near_results,
        "near_counts": {k: len(v) for k, v in near_results.items()},
        "exact_normalized": exact_norm,
        "original_checks": original_checks,
        "templates": templates, "template_cross_hits": template_cross,
        "documents": doc_summary,
    }


def make_exclusions(audit_c, audit_b, dedup, prot):
    """Decide pre-registered exclusions before any model outcome is observed."""
    c_excl: dict[str, list[str]] = defaultdict(list)
    b_excl: dict[str, list[str]] = defaultdict(list)
    # 1) Row-level common audit findings.
    for r in audit_c["rows"]:
        if r["row_audit_eligible"] is False:
            c_excl[r["id"]].extend(r["row_reasons"] or ["row_audit"])
    for r in audit_b["rows"]:
        if r["row_audit_eligible"] is False:
            b_excl[r["original_id"]].extend(r["row_reasons"] or ["row_audit"])
    # 2) Near duplicate inside B train: exclude both original groups in each hit.
    within_b = dedup["near_results"]["Btrain__vs__Btrain"]
    for h in within_b:
        ids_a = sorted({x["original_id"] for x in h["a_occurrences"]})
        ids_b = sorted({x["original_id"] for x in h["b_occurrences"]})
        for gid in ids_a + ids_b:
            b_excl[gid].append("within_Btrain_near_duplicate")
    # 3) Source/document conflicts:
    #    - any URL shared by B train and C train -> remove the whole C doc and B G-source group from both pools;
    #    - any URL shared by C train and B historical eval -> remove C doc from training to be safe.
    for hit in dedup["documents"]["url_overlaps"]:
        c_docs = hit["c_docs"]
        c_splits = {r["split"] for r in hit["c_rows"]}
        b_splits = {k: v for k, v in hit["b_rows_by_split"].items() if v}
        reason = f"shared_document_URL:{hit['b_source_id']}"
        if c_splits & {"train"} and b_splits.get("Btrain", 0) > 0:
            # Train-train shared document: symmetric source-group removal.
            for doc in c_docs:
                for row in jl(C_REL / "train.jsonl"):
                    if any(r["id"] == row["id"] and r["split"] == "train" for r in hit["c_rows"]):
                        c_excl[row["id"]].append(reason + ":train_train_source_group")
                # match by c_rows below directly (documents may have train and eval; only train removed)
            for cr in hit["c_rows"]:
                if cr["split"] == "train":
                    c_excl[cr["id"]].append(reason + ":train_train_source_group")
            for r in audit_b["rows"]:
                if r["source_id"] == hit["b_source_id"]:
                    b_excl[r["original_id"]].append(reason + ":train_train_source_group")
        if c_splits & {"train"} and (b_splits.get("Bvalidation", 0) or b_splits.get("Bholdout", 0) or b_splits.get("Bclean", 0)):
            # Training-vs-historical-B-eval conflict; B eval is not used as common test, but
            # removing the C training document is conservative and symmetric for both arms.
            for cr in hit["c_rows"]:
                if cr["split"] == "train":
                    c_excl[cr["id"]].append(reason + ":B_historical_eval_doc_conflict")
            for r in audit_b["rows"]:
                if r["source_id"] == hit["b_source_id"]:
                    b_excl[r["original_id"]].append(reason + ":B_historical_eval_doc_conflict")
    # 4) Any near/exact hits between either train pool and common E would remove the affected source group.
    #    The pre-result audit found zero; if a future rerun finds hits, remove train originals implicated and
    #    record them explicitly rather than silently ignoring.
    def handle_train_eval(group_a, train_side):
        hits = dedup["near_results"][f"{group_a}__vs__Ecommon"]
        exacts = dedup["exact_normalized"].get(f"{group_a}__vs__Ecommon", {})
        affected_ids = set()
        for h in hits:
            for occ in h["a_occurrences"]:
                affected_ids.add(occ["id"])
        for ex in exacts.get("exact_surfaces", []):
            for occ in ex["a_occurrences"]:
                affected_ids.add(occ["id"])
        for nr in exacts.get("normalized_hits", []):
            for occs in nr["a_occurrences"]:
                for occ in occs:
                    affected_ids.add(occ["id"])
        for ident in affected_ids:
            if train_side == "C":
                c_excl[ident].append("common_eval_near_exact_conflict")
            else:
                row = next((r for r in audit_b["rows"] if r["id"] == ident), None)
                if row:
                    b_excl[row["original_id"]].append("common_eval_near_exact_conflict")
    handle_train_eval("Ctrain", "C")
    handle_train_eval("Btrain", "B")
    # Normalize lists to unique sorted.
    c_excl = {k: sorted(set(v)) for k, v in c_excl.items() if v}
    b_excl = {k: sorted(set(v)) for k, v in b_excl.items() if v}
    return c_excl, b_excl


def run(work: Path):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    decisions_path = C_RUN / "05_audit_decisions.json"
    decisions = json.loads(decisions_path.read_text("utf-8"))
    prot = Protection(decisions_path)
    audit_c = audit_c211(prot)
    audit_b_result = audit_b(prot, decisions)
    # All source rows for dedup (dev/B eval are never mutated).
    all_rows = {
        "Ctrain": jl(C_REL / "train.jsonl"), "Cvalidation": jl(ROOT / "data/validation/c211_validation.jsonl"), "Choldout": jl(ROOT / "data/holdout/c211_holdout.jsonl"),
        "Btrain": jl(B_DIR / "train.jsonl"), "Bvalidation": jl(B_DIR / "validation.jsonl"),
        "Bholdout": jl(B_DIR / "holdout.jsonl"), "Bclean": jl(ROOT / "round2/B/clean.jsonl"), "dev": jl(DEV),
    }
    dedup = dedup_audit(all_rows, decisions)
    c_excl, b_excl = make_exclusions(audit_c, audit_b_result, dedup, prot)

    # Build final eligibility tables.
    c_rows = []
    for r in audit_c["rows"]:
        if r["origin_set"] != "Ctrain":
            continue
        reasons = sorted(set(([] if r["row_audit_eligible"] else r["row_reasons"]) + c_excl.get(r["id"], [])))
        c_rows.append({**r, "final_eligible": not reasons, "final_exclude_reasons": reasons})
    b_rows = []
    for r in audit_b_result["rows"]:
        reasons = sorted(set(([] if r["row_audit_eligible"] else r["row_reasons"]) + b_excl.get(r["original_id"], [])))
        b_rows.append({**r, "final_eligible": not reasons, "final_exclude_reasons": reasons})
    b_orig_status = {}
    for r in b_rows:
        gid = r["original_id"]
        s = b_orig_status.setdefault(gid, {"original_id": gid, "rows": 0, "eligible_rows": 0, "exclusion_reasons": set(), "source_id": r["source_id"]})
        s["rows"] += 1
        s["eligible_rows"] += int(r["final_eligible"])
        s["exclusion_reasons"].update(r["final_exclude_reasons"])
    for s in b_orig_status.values():
        s["exclusion_reasons"] = sorted(s["exclusion_reasons"])
        s["eligible_original"] = s["eligible_rows"] > 0 and not s["exclusion_reasons"]
    c_orig_status = {r["id"]: {"original_id": r["id"], "eligible": r["final_eligible"], "reasons": r["final_exclude_reasons"],
                               "source_id": r["source_id"], "row_id": r["id"]} for r in c_rows}

    # Reason attribution for reporting: row-level failures first, then group exclusions.
    c_reason_summary = Counter()
    for r in c_rows:
        if not r["final_eligible"]:
            for x in r["final_exclude_reasons"]:
                c_reason_summary[x] += 1
    b_orig_reason_summary = Counter()
    for s in b_orig_status.values():
        if not s["eligible_original"]:
            for x in s["exclusion_reasons"]:
                b_orig_reason_summary[x] += 1
    b_row_reason_summary = Counter()
    for r in b_rows:
        for x in r["final_exclude_reasons"]:
            b_row_reason_summary[x] += 1

    summary = {
        "schema": "paired_pre_result_audit_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "decision_scope": "Frozen before any D1/D2 model output. Only original C2.1.1 train and B v2.0 train candidates; B validation/holdout/clean never returned; official dev never altered.",
        "common_rules": {
            "official_hard": ["text_wrong/text_correct present and nonempty", "length 10–80", "equal-length minimal correction", "error sentence 2–4 actual changed characters", "only six allowed error families", "clean sentence verbatim unchanged"],
            "self_imposed_conservative": ["changed characters (both sides) inside GB2312 first-level set", "C2.1.1 curated-entity/context detectors + unresolved organization/memorial candidates and numeric/unit spans cannot be edited", "ambiguous lexical-pair exclusions from frozen C2.1.1 decisions", "near-duplicate three-threshold gate with thresholds orig>=78/mask>=82/char-3gram-Jaccard>=0.48", "source-group exclusion for confirmed shared-document overlap", "near-duplicate exclusion within B train for both original groups in either hit"],
            "provenance": ["C: release=accepted ledger states, manifest/ledger/decisions hash, text binding, events/metadata replay, protection recheck", "B: original_id→source_audit binding, source/domain/split/text/status, sources.csv, raw paragraph/line containment; B labels are AUTO_PASS machine only"],
            "not_claimed": ["No new human annotation or human review signoff", "GB2312 first-level is not an official rare-character list", "dev has no document metadata and was only text/near-checked", "B ORIG1/ORIG2 lack per-article document keys; their document-level coverage is limited"],
        },
        "C2_1_1": audit_c["summary"], "B": audit_b_result["summary"],
        "dedup": dedup,
        "pre_result_exclusions": {
            "C_original_excluded": len(c_excl), "C_original_eligible": sum(1 for s in c_orig_status.values() if s["eligible"]),
            "C_reasons_by_original": dict(c_reason_summary), "C_exclusions": c_excl,
            "B_original_excluded": sum(1 for s in b_orig_status.values() if not s["eligible_original"]),
            "B_original_eligible_with_any_row": sum(1 for s in b_orig_status.values() if s["eligible_original"]),
            "B_reasons_by_original": dict(b_orig_reason_summary), "B_reasons_by_row": dict(b_row_reason_summary),
            "B_exclusions": b_excl,
        },
        "eligible_candidates": {
            "Ctrain": [{"id": r["id"], "source_id": r["source_id"], "doc_id": r["doc_id"], "url": r["url"],
                        "bucket": r["bucket"], "length": r["len"], "actual_changed": r["actual_changed"], "types": r["types"]}
                       for r in c_rows if r["final_eligible"]],
            "Btrain_rows": [{"id": r["id"], "original_id": r["original_id"], "source_id": r["source_id"], "url": r["url"],
                             "bucket": r["bucket"], "length": r["len"], "is_error": bool(r["is_error"]),
                             "actual_changed": r["actual_changed"], "types": r["types"]}
                            for r in b_rows if r["final_eligible"]],
            "Btrain_originals": sorted(s["original_id"] for s in b_orig_status.values() if s["eligible_original"]),
        },
    }
    write_json(work / "data_audit.json", summary)
    write_jsonl(work / "row_audit_c211_b.jsonl", [
        {k: v for k, v in r.items() if k not in ("entity_hits", "numeric_hits")}
        for r in c_rows + [x for x in audit_c["rows"] if x["origin_set"] != "Ctrain"]
    ])
    write_jsonl(work / "row_audit_b_all.jsonl", [
        {k: v for k, v in r.items() if k not in ("entity_hits", "numeric_hits")} for r in b_rows
    ])
    # Row-level audit CSV is convenient and preserves all statuses.
    flat_fields = ["origin_set", "split", "row_index", "line_no", "id", "original_id", "group_id", "source_id", "doc_key", "url",
                   "len", "bucket", "is_error", "actual_changed", "event_count", "types", "row_audit_eligible",
                   "row_reasons", "final_eligible", "final_exclude_reasons", "audit_status", "review_method",
                   "text_correct_sha256", "text_wrong_sha256", "row_sha256"]
    write_csv(work / "row_audit.csv", [
        {**r, "types": "|".join(r.get("types", [])), "row_reasons": "|".join(r.get("row_reasons", [])),
         "final_exclude_reasons": "|".join(r.get("final_exclude_reasons", []))}
        for r in c_rows + b_rows
    ], flat_fields)
    write_json(work / "eligible_candidates.json", {
        "schema": "eligible_candidates_v1", "written_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_sha256": sha_file(work / "data_audit.json"),
        **summary["eligible_candidates"],
    })
    print(json.dumps({
        "C_eligible": summary["pre_result_exclusions"]["C_original_eligible"],
        "B_rows_eligible": len(summary["eligible_candidates"]["Btrain_rows"]),
        "B_originals_eligible": len(summary["eligible_candidates"]["Btrain_originals"]),
        "C_excl": summary["pre_result_exclusions"]["C_original_excluded"],
        "B_orig_excl": summary["pre_result_exclusions"]["B_original_excluded"],
        "C_reasons": summary["pre_result_exclusions"]["C_reasons_by_original"],
        "B_reasons": summary["pre_result_exclusions"]["B_reasons_by_original"],
        "near_counts": dedup["near_counts"],
        "doc_url_overlaps": len(dedup["documents"]["url_overlaps"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    run(Path(args.work))
