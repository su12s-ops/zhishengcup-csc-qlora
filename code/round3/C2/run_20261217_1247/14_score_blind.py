# -*- coding: utf-8 -*-
"""Combine my blind answers, hash them, then reveal reference and score."""
import json, hashlib, re
from pathlib import Path

RUN = Path(__file__).resolve().parent
BR = RUN / "14_blind_review"
files = sorted(BR.glob("blind_answers_*.tsv"))
ans = {}
for f in files:
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        bid, _, txt = line.partition("\t")
        if bid in ans: print("DUP", bid)
        ans[bid] = txt
print("answers", len(ans), "files", len(files))
inp = [json.loads(x) for x in (BR / "blind_input.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
assert len(ans) == len(inp) == 500
missing = [x["blind_id"] for x in inp if x["blind_id"] not in ans]
print("missing", missing[:20], len(missing))
# hash BEFORE looking at reference: write manifest
manifest = {"answer_files": [f.name for f in files], "n": len(ans),
            "sha256_of_concatenated_answers": hashlib.sha256("\n".join(f"{k}\t{ans[k]}" for k in sorted(ans)).encode()).hexdigest(),
            "input_sha256": (BR / "blind_input.sha256.txt").read_text().strip()}
(BR / "blind_answers_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
# build answers jsonl
with open(BR / "blind_answers.jsonl", "w", encoding="utf-8") as f:
    for x in inp:
        f.write(json.dumps({"blind_id": x["blind_id"], "answer": ans[x["blind_id"]]}, ensure_ascii=False) + "\n")

key = json.loads((BR / "blind_key.json").read_text(encoding="utf-8"))
rows = {}
for sp in ["train", "validation", "holdout"]:
    for l in (RUN / "11_release" / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l); rows[r["id"]] = r
meta = {m["id"]: m for m in [json.loads(x) for x in (RUN / "11_release" / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]}

res = []; exact = 0; lens = 0
for x in inp:
    bid = x["blind_id"]; rid = key[bid]; ref = rows[rid]["text_correct"]; a = ans[bid]; w = x["text_wrong"]
    same = (a == ref); exact += same
    if len(a) != len(w): lens += 1
    res.append({"blind_id": bid, "id": rid, "text_wrong": w, "independent_answer": a, "reference_answer": ref,
                "exact_match": same, "len_equal": len(a) == len(w), "split": meta[rid]["split"],
                "source_id": meta[rid]["source_id"], "event_count": meta[rid]["event_count"],
                "diff_count": meta[rid]["diff_count"], "run_count": meta[rid]["run_count"]})
print("exact", exact, "/500", exact / 500, "lenmismatch", lens)
print("mismatches:", [ (r["blind_id"], r["id"]) for r in res if not r["exact_match"] ][:50])
(BR / "blind_review_raw.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in res) + "\n", encoding="utf-8")
(BR / "blind_review_summary.json").write_text(json.dumps({"n":500,"exact_match":exact,"accuracy":round(exact/500,4),"len_mismatch":lens}, ensure_ascii=False), encoding="utf-8")
