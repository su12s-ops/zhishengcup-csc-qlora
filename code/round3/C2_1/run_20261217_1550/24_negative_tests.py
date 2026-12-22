# -*- coding: utf-8 -*-
"""24_negative_tests: 在临时副本注入故障，验证 19_verify_release.py 能在内容规则上识别（非仅哈希变化）。

做法：复制 19_release_partial_v1 → 改内容 → 重算 accepted_manifest 的文件哈希（使哈希门不再先拦截）→
调用 19_verify_release.py（子进程）→ 断言 exit!=0 且 errors 含预期 tag。
"""
import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = HERE / "19_release_partial_v1"
BASE = HERE / "24_negative_tests"
VER = HERE / "19_verify_release.py"
PY = sys.executable


def rehash(d):
    man = json.loads((d / "accepted_manifest.json").read_text(encoding="utf-8"))
    for fn in man["files"]:
        man["files"][fn] = hashlib.sha256((d / fn).read_bytes()).hexdigest()
    (d / "accepted_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")


def load(d):
    man = json.loads((d / "accepted_manifest.json").read_text(encoding="utf-8"))
    meta = [json.loads(x) for x in (d / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = {}
    for s in ["train", "validation", "holdout"]:
        rows[s] = [json.loads(x) for x in (d / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
    return man, meta, rows


def save(d, man, meta, rows):
    for s in ["train", "validation", "holdout"]:
        (d / f"{s}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows[s]) + "\n", encoding="utf-8")
    (d / "metadata.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in meta) + "\n", encoding="utf-8")
    rehash(d)


def run(d):
    r = subprocess.run([PY, "-B", str(VER), str(d)], capture_output=True, text=True, encoding="utf-8", errors="ignore")
    try:
        rep = json.loads((d / "verification_report.json").read_text(encoding="utf-8"))
        tags = sorted(set(e["tag"] for e in rep["errors"]))
    except Exception:
        tags = ["NO_REPORT"]
    return r.returncode, tags


def main():
    if BASE.exists(): shutil.rmtree(BASE)
    BASE.mkdir(parents=True)
    results = []

    def case(name, mutate, expect):
        d = BASE / name
        shutil.copytree(REL, d)
        mutate(d)
        rc, tags = run(d)
        ok = rc != 0 and expect in tags
        results.append({"case": name, "exit": rc, "expected_tag": expect, "tags": tags[:20], "pass": ok})
        return ok

    clean = BASE / "clean"; shutil.copytree(REL, clean); rc, tags = run(clean)
    results.append({"case": "clean", "exit": rc, "tags": tags[:10], "pass": rc == 0 and not tags})

    # 1) status pending / unknown 混入
    def m_status(v):
        def f(d):
            man, meta, rows = load(d); meta[0]["audit_status"] = v; save(d, man, meta, rows)
        return f
    case("status_pending", m_status("pending"), "audit_status_whitelist")
    case("status_unknown", m_status("unknown_state"), "audit_status_whitelist")

    # 2) review evidence 哈希错配
    def m_rev(d):
        man, meta, rows = load(d); meta[0]["c21_review"]["review_evidence_sha256"] = "0" * 64; save(d, man, meta, rows)
    case("review_hash_mismatch", m_rev, "review_evidence")

    # 3) bucket 错
    def m_bucket(d):
        man, meta, rows = load(d); meta[0]["bucket"] = "1-9"; save(d, man, meta, rows)
    case("bucket_wrong", m_bucket, "bucket")

    # 4) source hash 错
    def m_src(d):
        man, meta, rows = load(d); meta[0]["snapshot_sha256"] = "0" * 64; save(d, man, meta, rows)
    case("source_hash_wrong", m_src, "source_hash_field")

    # 5) 跨集重复
    def m_cross(d):
        man, meta, rows = load(d)
        rows["train"][0]["text_correct"] = rows["validation"][0]["text_correct"]
        rows["train"][0]["text_wrong"] = rows["validation"][0]["text_correct"]
        save(d, man, meta, rows)
    case("cross_exact", m_cross, "cross_exact")

    # 6) 同集 exact 重复
    def m_dup(d):
        man, meta, rows = load(d); rows["train"][1]["text_correct"] = rows["train"][0]["text_correct"]; save(d, man, meta, rows)
    case("dup_correct", m_dup, "dup_correct")

    # 7) diff 范围：把一条含错行改成 clean（metadata 不改）
    def m_clean(d):
        man, meta, rows = load(d)
        for r in rows["train"]:
            if r["text_wrong"] != r["text_correct"]:
                r["text_wrong"] = r["text_correct"]; break
        save(d, man, meta, rows)
    case("wrong_to_clean_diff", m_clean, "clean_events")

    # 8) 专名 protected_true 混入 accepted（把 C2-0000 加进 train）
    def m_pt(d):
        man, meta, rows = load(d)
        c2 = json.loads((HERE.parents[2] / "round3" / "C2" / "run_20261217_1247" / "11_release" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
        # 该行是 C2-0000（train 第一行）
        rows["train"].append(c2)
        m0 = [json.loads(x) for x in (HERE.parents[2] / "round3" / "C2" / "run_20261217_1247" / "11_release" / "metadata.jsonl").read_text(encoding="utf-8").splitlines()][0]
        m0 = copy.deepcopy(m0); m0["audit_status"] = "c21_partial_v1_accepted"; m0["c21_review"] = {"review_evidence_sha256": "x"}
        meta.append(m0); man["n"] += 1; man["by_split"]["train"] += 1; man["gap_to_1000"] -= 1
        (d / "accepted_manifest.json").write_text(json.dumps(man, ensure_ascii=False), encoding="utf-8")
        save(d, man, meta, rows)
    case("protected_true_accepted", m_pt, "protected_true_accepted")

    # ---- 正向边界：bucket 函数 + 合法样例 ----
    import importlib.util
    sp = importlib.util.spec_from_file_location("v19", VER); V = importlib.util.module_from_spec(sp); sp.loader.exec_module(V)
    okb = all(V.bucket_of(n) == exp for n, exp in
              [(10, "10-20"), (20, "10-20"), (21, "21-30"), (30, "21-30"), (31, "31-40"), (40, "31-40"), (41, "41-50"),
               (50, "41-50"), (51, "51-60"), (60, "51-60"), (61, "61-70"), (70, "61-70"), (71, "71-80"), (80, "71-80")])
    okb = okb and V.bucket_of(9) is None and V.bucket_of(81) is None
    results.append({"case": "bucket_boundaries_positive", "pass": bool(okb), "detail": "10/20/21/30/31/40/41/50/51/60/61/70/71/80 ok; 9,81 rejected"})

    meta = [json.loads(x) for x in (REL / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    four = sum(1 for m in meta if m.get("run_count") == 4 and m.get("diff_count") == 4)
    mixed = sum(1 for m in meta if m.get("combination") in ("两类混合", "三类及以上混合"))
    cleanrows = sum(1 for m in meta if m.get("event_count") == 0)
    results.append({"case": "positive_mixed_and_four", "pass": (four > 0 and mixed > 0 and cleanrows > 0),
                    "detail": {"four_dispersed": four, "mixed": mixed, "clean": cleanrows}})

    out = {"n_cases": len(results), "passed": sum(1 for x in results if x["pass"]), "cases": results}
    (BASE / "negative_tests_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n": out["n_cases"], "passed": out["passed"]}, ensure_ascii=False))
    for r in results:
        if not r["pass"]: print("FAIL", r)
    return 0 if out["passed"] == out["n_cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
