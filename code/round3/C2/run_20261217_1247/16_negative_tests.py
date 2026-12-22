# -*- coding: utf-8 -*-
"""Negative tests: temp copies with injected defects must be caught (non-zero + diagnostics), then clean rerun."""
import json, shutil, subprocess, sys, hashlib
from pathlib import Path

RUN = Path(__file__).resolve().parent
SRC = RUN / "11_release"
BASE = RUN / "16_negative_tests"
PY = sys.executable
VER = RUN / "12_verify_release.py"


def h(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_case(name):
    d = BASE / name
    r = subprocess.run([PY, "-B", str(VER), str(d)], capture_output=True, text=True, encoding="utf-8", errors="ignore")
    rep = json.loads((d / "verification_report.json").read_text(encoding="utf-8"))
    tags = sorted(set(e["tag"] for e in rep["errors"]))
    return {"case": name, "exit": r.returncode, "n_errors": len(rep["errors"]), "tags": tags}


def main():
    if BASE.exists(): shutil.rmtree(BASE)
    BASE.mkdir(parents=True)
    for n in ["clean"]:
        shutil.copytree(SRC, BASE / n)

    # 1) proper-name tamper: change a text_wrong char inside a protected span (上市公司)
    d = BASE / "case_protected"; shutil.copytree(SRC, d)
    meta = [json.loads(x) for x in (d / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = {sp: [json.loads(x) for x in (d / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines()] for sp in ["train", "validation", "holdout"]}
    hit = None
    for m in meta:
        for p in m.get("protected_spans", []):
            if p["text"] == "上市公司" and len(m["events"]) >= 1:
                hit = (m, p); break
        if hit: break
    assert hit, "no protected span sample"
    m, p = hit
    for r in rows[m["split"]]:
        if r["id"] == m["id"]:
            s = p["start"]; w = r["text_wrong"]
            # replace one char in protected span with another common char (same length)
            r["text_wrong"] = w[:s] + "市" + w[s + 1:]
            break
    for sp in rows: (d / f"{sp}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows[sp]) + "\n", encoding="utf-8")

    # 2) source hash error
    d = BASE / "case_source_hash"; shutil.copytree(SRC, d)
    mm = [json.loads(x) for x in (d / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    mm[0]["snapshot_sha256"] = "0" * 64
    (d / "metadata.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in mm) + "\n", encoding="utf-8")

    # 3) cross-set duplicate: make train row 0 text equal validation row 0 text_correct (both fields)
    d = BASE / "case_cross_dup"; shutil.copytree(SRC, d)
    tr = [json.loads(x) for x in (d / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    va = [json.loads(x) for x in (d / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
    tr[0]["text_correct"] = va[0]["text_correct"]; tr[0]["text_wrong"] = va[0]["text_correct"]
    (d / "train.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in tr) + "\n", encoding="utf-8")

    cases = ["clean", "case_protected", "case_source_hash", "case_cross_dup"]
    res = [run_case(c) for c in cases]
    # positive checks on clean outcome
    rep = json.loads((BASE / "clean" / "verification_report.json").read_text(encoding="utf-8"))
    pos = {"exit": res[0]["exit"], "errors": res[0]["n_errors"],
           "bins_71_80": rep["len_bins"]["71-80"], "four_dispersed_rows": rep["four_dispersed_rows"],
           "len_bins_sum": sum(rep["len_bins"].values()), "len_total": rep["n"]}
    # expected tags
    checks = {
        "clean_zero_exit": res[0]["exit"] == 0,
        "protected_caught": any("protected" in t for t in res[1]["tags"]) and res[1]["exit"] != 0,
        "source_hash_caught": any("hash" in t for t in res[2]["tags"]) and res[2]["exit"] != 0,
        "cross_dup_caught": any("cross" in t for t in res[3]["tags"]) and res[3]["exit"] != 0,
        "80char_ok": pos["bins_71_80"] == 50 and pos["len_bins_sum"] == pos["len_total"] == 1000,
        "four_spread_ok": pos["four_dispersed_rows"] == 84 and "four_dispersed" not in [e["tag"] for e in rep["errors"]],
    }
    out = {"cases": res, "positive": pos, "checks": checks, "file_hashes": {c: h(BASE / c / "metadata.jsonl") for c in cases}}
    (BASE / "negative_test_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
