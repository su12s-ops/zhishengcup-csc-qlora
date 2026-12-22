"""Frozen pairing of audited C2.1.1 and B independent originals.

Primary objective: maximize pair count via explicit bipartite max flow.
Among maximum matchings, lexicographically minimize (sum) supervised-token
difference, input-token difference, actual changed-character difference, then
a fixed-seed deterministic tie-break.  Any candidate with an exact tie is
ordered only by the fixed seed hash; no model output is consulted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "local_gpu"
sys.path.insert(0, str(HOME))
sys.path.insert(0, str(HERE := Path(__file__).resolve().parent))
import audit as A  # noqa: E402

ev = A.ev
sft = A.sft
BASE = HOME / "models" / "Qwen3-1.7B-Base"
C_REL = ROOT / "data/versions/c2_1_1"
B_DIR = ROOT / "data/versions/b_v2_0"
def split_path(name):
    return C_REL / "train.jsonl" if name == "train" else ROOT / f"data/{name}/c211_{name}.jsonl"


DEV = ROOT / "data/dev.jsonl"
MATCH_SEED = 20261216
TRAIN_SEED = 20261216


def sha_file(path: Path) -> str:
    return ev.sha256_file(Path(path))


def jl(path: Path):
    return [json.loads(x) for x in Path(path).read_text("utf-8-sig").splitlines() if x.strip()]


def write_json(path: Path, obj: Any):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]):
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: Path):
    return jl(path)


def stratum(r: dict[str, Any], b_side: bool) -> tuple[str, str, int]:
    is_err = bool(r["is_error"]) if b_side else r["actual_changed"] > 0
    return (r["bucket"], "error" if is_err else "clean", int(r["actual_changed"]))


def token_stats(rows: list[dict[str, Any]], tokenizer) -> dict[str, dict[str, Any]]:
    out = {}
    for r in rows:
        feat = sft.encode((r["id"], r["text_wrong"], r["text_correct"]), tokenizer, 256)
        if len(feat["input_ids"]) > 256:
            raise RuntimeError(f"input exceeds 256: {r['id']}")
        sup = sum(x != -100 for x in feat["labels"])
        out[r["id"]] = {
            "input_tokens": len(feat["input_ids"]),
            "prompt_tokens": len(feat["input_ids"]) - sup,
            "supervised_tokens": sup,
            "target_tokens_with_eos": sup,
            "target_tokens_no_eos": sup - 1,
            "eos_count": 1,
        }
    return out


class MinCostMaxFlow:
    def __init__(self, n: int):
        self.n = n
        self.graph: list[list[list]] = [[] for _ in range(n)]

    def add_edge(self, u: int, v: int, cap: int, cost: int, meta=None):
        fwd = [v, len(self.graph[v]), cap, cost, meta]
        rev = [u, len(self.graph[u]), 0, -cost, None]
        self.graph[u].append(fwd)
        self.graph[v].append(rev)
        return fwd

    def flow(self, s: int, t: int):
        n = self.n
        total_flow = 0
        total_cost = 0
        INF = 10**100
        while True:
            dist = [INF] * n
            inq = [False] * n
            prev_v = [-1] * n
            prev_e = [-1] * n
            dist[s] = 0
            q = deque([s]); inq[s] = True
            while q:
                u = q.popleft(); inq[u] = False
                for ei, e in enumerate(self.graph[u]):
                    v, rev, cap, cost, meta = e
                    if cap and dist[v] > dist[u] + cost:
                        dist[v] = dist[u] + cost
                        prev_v[v] = u; prev_e[v] = ei
                        if not inq[v]:
                            inq[v] = True
                            # SLF keeps the irregular cost graph fast.
                            if q and dist[v] < dist[q[0]]:
                                q.appendleft(v)
                            else:
                                q.append(v)
            if dist[t] == INF:
                break
            v = t
            while v != s:
                u = prev_v[v]; e = self.graph[u][prev_e[v]]
                e[2] -= 1
                self.graph[v][e[1]][2] += 1
                v = u
            total_flow += 1
            total_cost += dist[t]
        return total_flow, total_cost


def main(work: str, out_dir: str):
    work = Path(work).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = json.loads((work / "data_audit.json").read_text("utf-8"))
    eligible = json.loads((work / "eligible_candidates.json").read_text("utf-8"))
    if eligible["audit_sha256"] != sha_file(work / "data_audit.json"):
        raise RuntimeError("eligible candidates do not match current audit")
    C_train_rows = jl(C_REL / "train.jsonl")
    B_train_rows = jl(B_DIR / "train.jsonl")
    C_raw = {r["id"]: r for r in C_train_rows}
    B_raw = {r["id"]: r for r in B_train_rows}
    C_index = {r["id"]: i for i, r in enumerate(C_train_rows)}
    B_index = {r["id"]: i for i, r in enumerate(B_train_rows)}
    C_meta = {r["id"]: r for r in jl(C_REL / "metadata.jsonl")}
    B_sources = {r["source_id"]: r for r in csv.DictReader((ROOT / "round2/B/sources.csv").open("r", encoding="utf-8-sig", newline=""))}
    Celig = eligible["Ctrain"]
    Belig_rows = eligible["Btrain_rows"]
    Belig_orig = eligible["Btrain_originals"]
    if len({r["id"] for r in Celig}) != len(Celig) or len({r["original_id"] for r in Belig_rows}) != len({r["original_id"] for r in Belig_rows}):
        pass
    if set(r["original_id"] for r in Belig_rows) != set(Belig_orig):
        raise RuntimeError("eligible B rows and originals differ")
    tokenizer = sft.tokenizer(BASE)
    # Actual same-tokenizer measurements for every eligible candidate row.
    c_rows = [C_raw[r["id"]] for r in Celig]
    b_rows = [B_raw[r["id"]] for r in Belig_rows]
    cts = token_stats(c_rows, tokenizer)
    bts = token_stats(b_rows, tokenizer)
    # Persist raw measurements for independent recheck.
    write_json(work / "token_stats_Ctrain.json", cts)
    write_json(work / "token_stats_Btrain.json", bts)
    C = []
    for r in Celig:
        row = C_raw[r["id"]]
        C.append({
            **r, "stratum": stratum(r, False), "text": row,
            "row_index": C_index[r["id"]], "line_no": C_index[r["id"]] + 1,
            "text_correct_sha256": hashlib.sha256(row["text_correct"].encode("utf-8")).hexdigest(),
            "text_wrong_sha256": hashlib.sha256(row["text_wrong"].encode("utf-8")).hexdigest(),
            **cts[r["id"]],
        })
    C.sort(key=lambda r: hashlib.sha256(f"{MATCH_SEED}|C|{r['id']}".encode()).hexdigest())
    B_by_orig: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in Belig_rows:
        row = B_raw[r["id"]]
        B_by_orig[r["original_id"]].append({
            **r, "stratum": stratum(r, True), "text": row,
            "row_index": B_index[r["id"]], "line_no": B_index[r["id"]] + 1,
            "text_correct_sha256": hashlib.sha256(row["text_correct"].encode("utf-8")).hexdigest(),
            "text_wrong_sha256": hashlib.sha256(row["text_wrong"].encode("utf-8")).hexdigest(),
            **bts[r["id"]],
        })
    for g in B_by_orig:
        B_by_orig[g].sort(key=lambda r: r["id"])
    Borig = sorted(B_by_orig, key=lambda g: hashlib.sha256(f"{MATCH_SEED}|B|{g}".encode()).hexdigest())
    # Node indices.
    s = 0
    C_node = {r["id"]: 1 + i for i, r in enumerate(C)}
    B_node = {g: 1 + len(C) + i for i, g in enumerate(Borig)}
    t = 1 + len(C) + len(Borig)
    mcmf = MinCostMaxFlow(t + 1)
    for r in C:
        mcmf.add_edge(s, C_node[r["id"]], 1, 0, {"kind": "source_C"})
    for g in Borig:
        mcmf.add_edge(B_node[g], t, 1, 0, {"kind": "B_sink"})
    W_SUP, W_IN, W_CHAR = 10**23, 10**15, 10**14
    edge_choice = {}
    potential_edges = 0
    # For each C row, connect to each B original that has an eligible variant in
    # the exact same stratum; keep the best variant for tie/lexicographic costs.
    B_by_stratum: dict[tuple, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for g in Borig:
        for br in B_by_orig[g]:
            B_by_stratum[br["stratum"]].append((g, br))
    for cr in C:
        for g, br in B_by_stratum.get(cr["stratum"], []):
            sup_diff = abs(cr["supervised_tokens"] - br["supervised_tokens"])
            in_diff = abs(cr["input_tokens"] - br["input_tokens"])
            char_diff = abs(int(cr["actual_changed"]) - int(br["actual_changed"]))
            tie = int(hashlib.sha256(f"{MATCH_SEED}|edge|{cr['id']}|{g}|{br['id']}".encode()).hexdigest()[:8], 16)
            # If a B original has >1 variant in same stratum, select the same lexicographic minimum.
            cost = sup_diff * W_SUP + in_diff * W_IN + char_diff * W_CHAR + tie
            key = (cr["id"], g)
            if key not in edge_choice or cost < edge_choice[key]["cost"]:
                edge_choice[key] = {"cost": cost, "b_row_id": br["id"], "sup_diff": sup_diff, "in_diff": in_diff, "char_diff": char_diff, "tie": tie}
            potential_edges += 1
    rng_edge = random.Random(MATCH_SEED)
    # Deterministic edge insertion (seed-order plus explicit sorting by cost).
    for cr in C:
        rows_for_c = [(g, d) for (cid, g), d in edge_choice.items() if cid == cr["id"]]
        rows_for_c.sort(key=lambda gd: (gd[1]["cost"], gd[0]))
        for g, d in rows_for_c:
            mcmf.add_edge(C_node[cr["id"]], B_node[g], 1, d["cost"], {"kind": "pair", "c_id": cr["id"], "b_orig": g, **d})
    flow, flow_cost = mcmf.flow(s, t)
    # Recover matched edges from residual capacity.
    C_by_id = {r["id"]: r for r in C}
    B_by_id = {g: B_by_orig[g] for g in Borig}
    pairs = []
    for cr in C:
        u = C_node[cr["id"]]
        for e in mcmf.graph[u]:
            if e[4] and e[4].get("kind") == "pair" and e[2] == 0:  # used forward edge
                meta = e[4]
                g = meta["b_orig"]
                br = next(x for x in B_by_id[g] if x["id"] == meta["b_row_id"])
                pairs.append((cr, br, meta))
                break
    if len(pairs) != flow:
        raise RuntimeError("flow reconstruction mismatch")
    for cr, br, meta in pairs:
        if cr["stratum"] != br["stratum"]:
            raise RuntimeError("stratum mismatch in pair")
        if meta["sup_diff"] != abs(cr["supervised_tokens"] - br["supervised_tokens"]):
            raise RuntimeError("cost mismatch")
    # Stable content-derived pair id; base order is pair_id ascending.
    enriched = []
    for cr, br, meta in pairs:
        stratum_key = f"{cr['stratum'][0]}|{cr['stratum'][1]}|{cr['stratum'][2]}"
        pid = "P" + hashlib.sha256(
            f"{MATCH_SEED}|pair|{stratum_key}|{cr['id']}|{br['original_id']}|{br['id']}".encode()
        ).hexdigest()[:12]
        enriched.append((pid, cr, br, meta))
    enriched.sort(key=lambda x: x[0])
    if len({p[0] for p in enriched}) != len(enriched):
        raise RuntimeError("pair_id collision")
    # Check each original used once in each arm.
    if len({cr["id"] for _, cr, _, _ in enriched}) != len(enriched) or len({br["original_id"] for _, _, br, _ in enriched}) != len(enriched):
        raise RuntimeError("original reused in an arm")

    # Frozen row order = pair_id order.  Both arms receive the same pair-index
    # shuffle with fixed seed for each of three epochs.
    pair_ids = [p[0] for p in enriched]
    d1_rows = []
    d2_rows = []
    pair_ext = []
    for pid, cr, br, meta in enriched:
        crow = cr["text"]; brow = br["text"]
        if crow["id"] != cr["id"] or brow["id"] != br["id"]:
            raise RuntimeError("row/id mismatch")
        d1_rows.append({"id": crow["id"], "text_wrong": crow["text_wrong"], "text_correct": crow["text_correct"]})
        d2_rows.append({"id": brow["id"], "text_wrong": brow["text_wrong"], "text_correct": brow["text_correct"]})
        cm = C_meta[cr["id"]]
        pair_ext.append({
            "pair_id": pid, "stratum": f"{cr['stratum'][0]}|{cr['stratum'][1]}|{cr['stratum'][2]}",
            "length_bucket": cr["stratum"][0], "label": cr["stratum"][1], "actual_changed": cr["stratum"][2],
            "C_id": cr["id"], "C_original_id": cr["id"], "C_row_index": int(cr["row_index"]),
            "C_line_no": int(cr["line_no"]), "C_sha256": cr["text_correct_sha256"],
            "C_text_wrong_sha256": cr["text_wrong_sha256"], "C_source_id": cr["source_id"], "C_doc_id": cr["doc_id"], "C_url": cr["url"],
            "B_id": br["id"], "B_original_id": br["original_id"], "B_row_index": int(br["row_index"]),
            "B_line_no": int(br["line_no"]), "B_sha256": br["text_correct_sha256"],
            "B_text_wrong_sha256": br["text_wrong_sha256"], "B_source_id": br["source_id"], "B_url": br["url"],
            "C_length": cr["length"], "B_length": br["length"], "C_actual_changed": cr["actual_changed"], "B_actual_changed": br["actual_changed"],
            "C_input_tokens": cr["input_tokens"], "B_input_tokens": br["input_tokens"],
            "C_prompt_tokens": cr["prompt_tokens"], "B_prompt_tokens": br["prompt_tokens"],
            "C_supervised_tokens": cr["supervised_tokens"], "B_supervised_tokens": br["supervised_tokens"],
            "C_target_tokens_no_eos": cr["target_tokens_no_eos"], "B_target_tokens_no_eos": br["target_tokens_no_eos"],
            "input_token_diff": meta["in_diff"], "supervised_token_diff": meta["sup_diff"],
            "char_diff_count": meta["char_diff"], "length_diff": abs(int(cr["length"]) - int(br["length"])),
            "C_types": sorted({e["type"] for e in cm["events"]}),
            "B_types": sorted({e["error_type"] for e in brow["events"]}),
            "C_events": len(cm["events"]), "B_events": len(brow["events"]),
            "C_event_type_counts": dict(Counter(e["type"] for e in cm["events"])),
            "B_event_type_counts": dict(Counter(e["error_type"] for e in brow["events"])),
            "B_method": brow["method"], "C_genre": cm.get("genre"), "C_domain": cm.get("domain"), "B_domain": brow["domain"],
        })
    D1_ids = [r["id"] for r in d1_rows]; D2_ids = [r["id"] for r in d2_rows]
    orders1 = []; orders2 = []
    rng = random.Random(TRAIN_SEED)
    idx = list(range(len(d1_rows)))
    for _ in range(3):
        rng.shuffle(idx)
        orders1.append([D1_ids[i] for i in idx])
        orders2.append([D2_ids[i] for i in idx])
    # Assert the pair-index permutation is identical.
    assert all([D1_ids.index(x) for x in o1] == [D2_ids.index(x) for x in o2] for o1, o2 in zip(orders1, orders2))
    write_jsonl(out_dir / "D1_train.jsonl", d1_rows)
    write_jsonl(out_dir / "D2_train.jsonl", d2_rows)
    with (out_dir / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = list(pair_ext[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(pair_ext)
    write_json(out_dir / "pair_manifest.json", {
        "schema": "pair_manifest_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "matching_seed": MATCH_SEED, "training_seed": TRAIN_SEED,
        "audit_sha256": eligible["audit_sha256"], "n_pairs": len(enriched),
        "optimization": "maximize pair count (min-cost-max-flow until no augmenting path), then lexicographically minimize total supervised-token diff, total input-token diff, total actual-char diff, then fixed-seed edge hash tie",
        "edges_evaluated": potential_edges, "flow": flow, "total_internal_cost": flow_cost,
        "candidates_C": len(Celig), "candidates_B_originals": len(Belig_orig), "candidates_B_rows": len(Belig_rows),
        "pair_order": pair_ids, "pairs": pair_ext,
        "epoch_orders": {"D1": {str(i + 1): o for i, o in enumerate(orders1)}, "D2": {str(i + 1): o for i, o in enumerate(orders2)}},
        "epoch_order_sha256": {
            "D1": {str(i + 1): hashlib.sha256("\n".join(o).encode()).hexdigest() for i, o in enumerate(orders1)},
            "D2": {str(i + 1): hashlib.sha256("\n".join(o).encode()).hexdigest() for i, o in enumerate(orders2)},
        },
        "D1_sha256": sha_file(out_dir / "D1_train.jsonl"), "D2_sha256": sha_file(out_dir / "D2_train.jsonl"),
        "pair_manifest_path": str((out_dir / "pair_manifest.json").resolve()),
    })
    write_json(out_dir / "epoch_orders.json", {
        "seed": TRAIN_SEED, "base_order": pair_ids,
        "D1": {str(i + 1): o for i, o in enumerate(orders1)}, "D2": {str(i + 1): o for i, o in enumerate(orders2)},
        "D1_hashes": {str(i + 1): hashlib.sha256("\n".join(o).encode()).hexdigest() for i, o in enumerate(orders1)},
        "D2_hashes": {str(i + 1): hashlib.sha256("\n".join(o).encode()).hexdigest() for i, o in enumerate(orders2)},
        "same_pair_index_permutation": True,
    })
    eval_ids = {}
    for split, path in [("validation", ROOT / "data/validation/c211_validation.jsonl"), ("holdout", ROOT / "data/holdout/c211_holdout.jsonl")]:
        rows = jl(path)
        eval_ids[split] = {"path": str(path.resolve()), "n": len(rows), "sha256": sha_file(path), "ids": [r["id"] for r in rows]}
    devrows = jl(DEV)
    eval_ids["dev"] = {"path": str(DEV.resolve()), "n": len(devrows), "sha256": sha_file(DEV), "ids": [r["id"] for r in devrows]}
    write_json(out_dir / "eval_ids.json", {
        "schema": "frozen_eval_ids_v1", "official_dev_untouched": True,
        "common_internal_validation": "C2.1.1 validation 61 (source C; internal validation only)",
        "historical_holdout": "C2.1.1 holdout 62 (previously used historically; confirmation)",
        "public_dev": "root dev.jsonl 300",
        "datasets": eval_ids,
    })
    # Matching and budget statistics.
    def sumstat(key: str):
        return sum(p[key] for p in pair_ext)
    strata_stats = {}
    for p in pair_ext:
        st = strata_stats.setdefault(p["stratum"], {"paired": 0, "C_ids": [], "B_original_ids": []})
        st["paired"] += 1; st["C_ids"].append(p["C_id"]); st["B_original_ids"].append(p["B_original_id"])
    B_variants_by_orig = {g: [r["stratum"] for r in B_by_orig[g]] for g in Borig}
    strata_full = {}
    for sk in sorted(set(r["stratum"] for r in C) | set(r["stratum"] for r in Belig_rows if False)):
        pass
    all_strata = []
    for b, l, ch in [(b, l, c) for b in ["10-20", "21-30", "31-40", "41-50", "51-60", "61-70", "71-80"]
                     for l in ["clean", "error"] for c in ([0] if l == "clean" else [2, 3, 4])]:
        all_strata.append(f"{b}|{l}|{ch}")
    for sk in all_strata:
        c_av = sum(1 for r in C if "|".join(map(str, r["stratum"])) == sk)
        b_av = sum(1 for g in Borig if any("|".join(map(str, s)) == sk for s in B_variants_by_orig[g]))
        st = strata_stats.get(sk, {"paired": 0, "C_ids": [], "B_original_ids": []})
        if c_av or b_av or st["paired"]:
            strata_full[sk] = {"C_candidates": c_av, "B_originals_with_variant": b_av, "paired": st["paired"],
                               "unmatched_C_in_stratum_before_global_assignment": c_av - st["paired"]}
    # Identify why each unmatched C original did not pair: no B original with a variant in
    # its stratum left unassigned (supply shortage vs B used in another stratum).
    pair_by_c = {p["C_id"]: p for p in pair_ext}
    used_b = {p["B_original_id"] for p in pair_ext}
    unmatched_details = []
    for cr in C:
        if cr["id"] in pair_by_c:
            continue
        skey = "|".join(map(str, cr["stratum"]))
        supply_orig = {g for g in Borig if any("|".join(map(str, s)) == skey for s in B_variants_by_orig[g])}
        free_supply = supply_orig - used_b
        if free_supply:
            why = "unassigned_supply_should_not_happen_in_maximum_matching"
        elif supply_orig:
            why = "stratum_supply_all_assigned_to_other_C_stratum_or_competition"
        else:
            why = "no_B_original_with_same_stratum"
        unmatched_details.append({"C_id": cr["id"], "stratum": skey, "supply_B_originals": len(supply_orig), "used_in_other_strata": len(supply_orig & used_b), "reason": why})
    # Type distribution from final selected rows (sample overlap allowed; event totals separate).
    C_event_counts = Counter(); C_sample_counts = Counter(); B_event_counts = Counter(); B_sample_counts = Counter()
    for p in pair_ext:
        for t, n in p["C_event_type_counts"].items():
            C_event_counts[t] += n; C_sample_counts[t] += 1
        for t, n in p["B_event_type_counts"].items():
            B_event_counts[t] += n; B_sample_counts[t] += 1
    budget = {}
    for arm in ("D1", "D2"):
        side = "C" if arm == "D1" else "B"
        inp = [p[f"{side}_input_tokens"] for p in pair_ext]
        sup = [p[f"{side}_supervised_tokens"] for p in pair_ext]
        budget[arm] = {
            "n": len(pair_ext), "unique_originals": len(pair_ext), "unique_docs": len({p["C_doc_id"] if arm == "D1" else p["B_source_id"] for p in pair_ext}),
            "input_tokens_per_epoch_sum": sum(inp), "input_tokens_per_epoch_mean": sum(inp) / len(inp),
            "input_tokens_per_epoch_min": min(inp), "input_tokens_per_epoch_max": max(inp),
            "supervised_tokens_per_epoch_sum": sum(sup), "supervised_tokens_per_epoch_mean": sum(sup) / len(sup),
            "supervised_tokens_per_epoch_min": min(sup), "supervised_tokens_per_epoch_max": max(sup),
            "input_token_exposure_3epochs": sum(inp) * 3, "supervised_token_exposure_3epochs": sum(sup) * 3,
            "sample_exposure_3epochs": len(pair_ext) * 3,
        }
    budget["differences"] = {
        "input_tokens_per_epoch_D2_minus_D1": budget["D2"]["input_tokens_per_epoch_sum"] - budget["D1"]["input_tokens_per_epoch_sum"],
        "input_tokens_relative_abs": abs(budget["D2"]["input_tokens_per_epoch_sum"] - budget["D1"]["input_tokens_per_epoch_sum"]) / budget["D1"]["input_tokens_per_epoch_sum"],
        "supervised_tokens_per_epoch_D2_minus_D1": budget["D2"]["supervised_tokens_per_epoch_sum"] - budget["D1"]["supervised_tokens_per_epoch_sum"],
        "supervised_tokens_relative_abs": abs(budget["D2"]["supervised_tokens_per_epoch_sum"] - budget["D1"]["supervised_tokens_per_epoch_sum"]) / budget["D1"]["supervised_tokens_per_epoch_sum"],
        "sum_abs_input_token_pair_diff": sumstat("input_token_diff"),
        "sum_abs_supervised_token_pair_diff": sumstat("supervised_token_diff"),
        "sum_abs_char_diff": sumstat("char_diff_count"),
    }
    source_conc = {}
    for arm in ("D1", "D2"):
        key = "C_source_id" if arm == "D1" else "B_source_id"
        cc = Counter(p[key] for p in pair_ext)
        source_conc[arm] = {
            "unique_sources": len(cc), "top_sources": cc.most_common(12),
            "top1_original_share": cc.most_common(1)[0][1] / len(pair_ext),
            "top3_original_share": sum(v for _, v in cc.most_common(3)) / len(pair_ext),
        }
    summary = {
        "schema": "pair_matching_summary_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "matching_seed": MATCH_SEED, "training_seed": TRAIN_SEED,
        "audit_sha256": eligible["audit_sha256"],
        "eligible_C_originals": len(C), "eligible_B_originals": len(Borig), "eligible_B_variant_rows": len(Belig_rows),
        "max_matching_pairs_N": len(enriched), "theoretical_stratum_upper_bound_after_audit": sum(min(v["C_candidates"], v["B_originals_with_variant"]) for v in strata_full.values()),
        "historical_403_estimate_not_used_as_cap": True,
        "flow_total_int_cost": flow_cost, "edges_evaluated": potential_edges,
        "strata": strata_full, "unmatched_C_count": len(unmatched_details), "unmatched_C_details": unmatched_details,
        "budget": budget, "source_concentration": source_conc,
        "error_types": {
            "C_events": dict(sorted(C_event_counts.items())), "C_samples_any_type": dict(sorted(C_sample_counts.items())),
            "B_events": dict(sorted(B_event_counts.items())), "B_samples_any_type": dict(sorted(B_sample_counts.items())),
            "note": "sample types may overlap; events and actual changed characters differ and are reported separately",
        },
        "C_event_total": sum(C_event_counts.values()), "B_event_total": sum(B_event_counts.values()),
        "selected_B_orig_multiple_eligible_but_one_chosen": sum(len(B_by_orig[g]) > 1 for g in used_b),
        "selection_by_correct_originals": True,
        "D1_ids": D1_ids, "D2_ids": D2_ids,
        "D1_sha256": sha_file(out_dir / "D1_train.jsonl"), "D2_sha256": sha_file(out_dir / "D2_train.jsonl"),
        "pair_csv_sha256": sha_file(out_dir / "pairs.csv"), "pair_manifest_sha256": sha_file(out_dir / "pair_manifest.json"),
        "eval_ids_sha256": sha_file(out_dir / "eval_ids.json"),
        "token_stats_Ctrain_sha256": sha_file(work / "token_stats_Ctrain.json"),
        "token_stats_Btrain_sha256": sha_file(work / "token_stats_Btrain.json"),
    }
    write_json(out_dir / "matching_summary.json", summary)
    print(json.dumps({
        "N": len(enriched), "theoretical_stratum_upper": summary["theoretical_stratum_upper_bound_after_audit"],
        "budget": budget, "source_concentration": source_conc,
        "error_types": summary["error_types"],
        "strata": {k: v for k, v in strata_full.items() if v["paired"]},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    main(args.work, args.out)
