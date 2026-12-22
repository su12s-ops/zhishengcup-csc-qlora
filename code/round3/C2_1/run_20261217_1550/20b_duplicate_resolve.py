# -*- coding: utf-8 -*-
"""20b_duplicate_resolve: 对 accepted 子集内 20_duplicate_check 命中的近重复对做处置。

规则：每对保留 event_count>0 的一条（若同为 0 或同为 >0，保留 id 较小者），另一条移出 accepted 并记 淘汰（近重复）。
结果写入 20_duplicate_resolution.json，并改写 16_review_ledger.jsonl 的 state（reject + state_rule）。
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"


def main():
    rep = json.loads((HERE / "20_duplicate_report.json").read_text(encoding="utf-8"))
    pairs = rep.get("id_pair_hits", [])
    meta = {m["id"]: m for m in (json.loads(x) for x in (C2 / "11_release/metadata.jsonl").read_text(encoding="utf-8").splitlines())}
    ledger = [json.loads(x) for x in (HERE / "16_review_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    acc = {r["id"] for r in ledger if r["state"] == "accept_asis"}
    drop = {}
    for p in pairs:
        a, b = p["a_id"], p["b_id"]
        if a not in acc or b not in acc: continue
        ea, eb = meta[a]["event_count"], meta[b]["event_count"]
        if ea > 0 and eb == 0: keep, dr = a, b
        elif eb > 0 and ea == 0: keep, dr = b, a
        else: keep, dr = (a, b) if a < b else (b, a)
        drop[dr] = {"keep": keep, "pair": p}
    for r in ledger:
        if r["id"] in drop:
            r["state"] = "reject"
            r["state_rule"] = "near_duplicate_dropped"
            r["reason"] = (r.get("reason", "") + " | 近重复冲突，保留 " + drop[r["id"]]["keep"]).strip()
    with open(HERE / "16_review_ledger.jsonl", "w", encoding="utf-8") as f:
        for r in ledger: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    res = {"n_pairs": len(pairs), "drop_ids": sorted(drop), "details": drop,
           "rule": "保留 event_count>0；并列保留 id 小者；另一条 淘汰（近重复）"}
    (HERE / "20_duplicate_resolution.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_pairs": len(pairs), "drop": sorted(drop)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
