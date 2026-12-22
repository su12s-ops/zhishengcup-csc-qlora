"""Read-only toward raw and generated splits. No dependency on the v2 generator."""

import re, sys, json, hashlib, csv, itertools, collections, statistics
from pathlib import Path
from collections import Counter
from rapidfuzz.fuzz import ratio
from pypinyin import pinyin, Style
from opencc import OpenCC

sys.path.insert(0, "src")
from common import read, lines, table, dump, sha, official, write
import audit as v1

if not __debug__:
    raise RuntimeError("audit needs assertions")
R = Path("round2")
B = R / "B"
splits = ["train", "validation", "holdout"]
conv = OpenCC("t2s")


def ident(t):
    return hashlib.sha256(t.encode()).hexdigest()[:12]


def verify_rule(e):
    a, b, t = e["correct"], e["wrong"], e["error_type"]
    assert a != b and 2 <= len(a) == len(b) and t in v1.types

    def spell(x, style):
        return [z[0] for z in pinyin(x, style=style)]

    x, y = spell(a, Style.NORMAL), spell(b, Style.NORMAL)
    if t == "homophone":
        assert spell(a, Style.TONE3) == spell(b, Style.TONE3)
    if t == "ime":
        assert x == y
    if t == "initial":
        assert x != y and [z[0] for z in x] == [z[0] for z in y]
    if t == "near":

        def norm(w):
            return (
                re.sub("([zcs])h", r"\1", w)
                .replace("ng", "n")
                .replace("l", "n")
                .replace("f", "h")
            )

        assert x != y and list(map(norm, x)) == list(map(norm, y))
    if t == "shape":
        change = "".join(i + j for i, j in zip(a, b) if i != j)
        assert (
            change
            in "规现 供拱 责贵 术木 司可 程呈 建健 备各 量里 府俯 准淮 估沽 施拖 构沟 场扬 理埋 检捡 调凋 围国 任住 料科 目日 序予 险检 录绿 位住 间问 容客 发友 计汁 村材 验脸 查杳 全金 限眼 已己 具其 项顶 择译 资姿 己已 未末".split()
        ), change
    if t == "word":
        assert len(a) >= 3 or a in "必须 必需 及其 制定".split()


def verify(r, s, d, expected_status="AUTO_PASS"):
    x, y = r["text_wrong"], r["text_correct"]
    assert (
        r["original_id"] == s["id"] == "S" + ident(y)
        and s["text"] == y
        and r["id"].startswith(s["id"] + "-B")
    )
    assert (
        r["source_id"] == s["source_id"]
        and s["domain"] == r["domain"]
        and r["split"] == s["split"]
    )
    assert (
        s["status"] == "AUTO_PASS"
        and r["review_status"] == expected_status
        and r["version"] == "v2.0"
        and r["seed"] == 88731
    )
    assert (
        10 <= len(x) == len(y) <= 80
        and conv.convert(y) == y
        and re.fullmatch("[一-龥，、]+[。？]", x)
    )
    es = r["events"]
    assert r["event_count"] == len(es) and r["error_types"] == [
        e["error_type"] for e in es
    ]
    dif = {i for i, (a, b) in enumerate(zip(x, y)) if a != b}
    assert r["char_diff"] == len(dif) <= 4
    assert all(
        re.fullmatch("[一-龥]{2}", x[i] + y[i])
        and y[i] not in "一二三四五六七八九十百千万亿零两"
        for i in dif
    )
    assert (x == y and not es and r["method"] == "identity") or (
        x != y and 2 <= len(es) <= 4 and r["method"] == "anchor"
    )
    last = -1
    for e in es:
        i, j = e["start"], e["end"]
        assert (
            last < i < j <= len(y)
            and {k: v for k, v in e.items() if k not in ["start", "end"]}
            == d[e["rule_id"]]
        )
        assert (
            x[i:j] == e["wrong"]
            and y[i:j] == e["correct"]
            and y.count(e["correct"]) == 1
            and e["wrong"] not in y
        )
        x = x[:i] + e["correct"] + x[j:]
        last = j
    assert x == y


def profile(rs):
    lens = sorted(len(r["text_correct"]) for r in rs)
    clean = sum(r["text_wrong"] == r["text_correct"] for r in rs)
    stats = dict(
        n=len(rs),
        clean=clean,
        ratio=round(100 * clean / len(rs), 2),
        sources=len(set(r["text_correct"] for r in rs)),
        mean=round(statistics.mean(lens), 2),
        length=[lens[0], statistics.median(lens), lens[int(0.95 * len(rs))], lens[-1]],
        bins=[
            sum(a <= v <= b for v in lens)
            for a, b in [(10, 29), (30, 39), (40, 54), (55, 70), (71, 80)]
        ],
        hist=Counter(lens),
    )
    if "events" in rs[0]:
        freq = Counter(e["correct"] + "→" + e["wrong"] for r in rs for e in r["events"])
        stats.update(
            events=Counter(r["event_count"] for r in rs),
            diff=Counter(r["char_diff"] for r in rs),
            types=Counter(t for r in rs for t in r["error_types"]),
            domains=Counter(r["domain"] for r in rs),
            rules=len(freq),
            top=freq.most_common(10),
            starts=Counter(r["text_correct"][:6] for r in rs).most_common(5),
            admin=sum(r["source_id"].startswith("G") for r in rs),
            should=sum("应当" in r["text_correct"] for r in rs),
            new_rows=sum(r["source_id"] != "ORIG1" for r in rs),
            new_sources=len(
                set(r["original_id"] for r in rs if r["source_id"] != "ORIG1")
            ),
        )
    return stats


def main():
    for manifest in ["official/SHA256SUMS.txt", "data/SHA256SUMS.txt"]:
        for line in Path(manifest).read_text("utf8").splitlines():
            h, p = line.split("  ")
            assert sha(p) == h
            if manifest.startswith("official"):
                assert sha(Path("official/kit") / p) == h
    ds = {
        s: read(B / (s + ".jsonl"))
        for s in splits + ["clean", "train_low", "train_high", "train_mix"]
    }
    for k, v in ds.items():
        rows, answered = official.read_dataset(B / (k + ".jsonl"))
        assert answered and rows == [
            (r["id"], r["text_wrong"], r["text_correct"]) for r in v
        ]
    old = {s: read(f"data/{s}/{s}.jsonl") for s in splits}
    pre = {s["id"]: s for s in read("data/cleaned/accepted.jsonl")}
    od = {e["rule_id"]: e for e in read("data/dictionaries/confusions.jsonl")}
    dev = read("data/dev.jsonl")
    rules = read(B / "rules.jsonl")
    d = {e["rule_id"]: e for e in rules}
    assert len(d) == len(rules) == len({e["wrong"] for e in rules})
    for e in rules:
        verify_rule(e)
    queue = []
    ledger = []

    def record(r, reason, stage, required=True):
        i = r["id"]
        x, y = r.get("text_wrong", r.get("text")), r.get("text_correct", r.get("text"))
        es = " ".join(
            str(e["start"])
            + " "
            + e["wrong"]
            + "→"
            + e["correct"]
            + " "
            + e["error_type"]
            for e in r.get("events", [])
        )
        ledger.append(
            dict(
                id=i,
                stage=stage,
                source=r["source_id"],
                status=reason,
                manual=False,
                fingerprint=ident(x + "|" + y),
            )
        )
        if required:
            queue.append(
                dict(
                    阶段=stage,
                    编号=i,
                    来源=r["source_id"],
                    待核原因=reason,
                    输入=x,
                    目标=y,
                    零基位置与事件=es,
                    语义通顺="",
                    错误自然="",
                    答案唯一="",
                    类别准确="",
                    结论="",
                    建议答案="",
                    审核人="",
                    备注="",
                )
            )

    for r in read("data/rejected/sentences.jsonl"):
        record(r, r["reason"], "v1原句")
    safe_pairs = {(a["correct"], a["wrong"]) for a in rules}
    for split, rs in old.items():
        for r in rs:
            v1.check(r, pre[r["original_id"]], od)
            assert r["split"] == split
            risky = [
                e["wrong"]
                for e in r["events"]
                if (e["correct"], e["wrong"]) not in safe_pairs
                or e["error_type"] in ["initial", "ime", "word"]
            ]
            record(
                r,
                "旧词对语境与歧义待核 " + "、".join(risky) if risky else "AUTO_PASS",
                "v1仅存档或冒烟",
                bool(risky),
            )
    reg = {
        a["source_id"]: a
        for a in csv.DictReader((B / "sources.csv").open(encoding="utf-8-sig"))
    }
    docs = {}
    for item in json.loads((R / "raw/catalog.json").read_text("utf8")):
        sid = item["source_id"]
        doc = json.loads((R / f"raw/{sid}.json").read_text("utf8"))
        assert all(doc[k] == reg[sid][k] == v for k, v in item.items())
        assert (
            doc["url"].startswith("https://www.gov.cn/gongbao/")
            and len(doc["html_sha256"]) == 64
            and doc["html_sha256"] == reg[sid]["html_sha256"]
        )
        docs[sid] = {p["p"]: p["text"] for p in doc["paragraphs"]}
    sources = read(B / "source_audit.jsonl")
    assert len(sources) == sum(len(z) for z in docs.values()) + len(pre) + int(
        reg["ORIG2"]["candidates"]
    )
    accepted = {}
    assignments = {}
    for s in sources:
        sid, i = s["source_id"], s["line"]
        assert reg[sid]["license"] and reg[sid]["method"]
        if sid in docs:
            assert docs[sid][i] == s["text"] and s["domain"] == reg[sid]["domain"]
            assert assignments.setdefault(sid, s["split"]) == s["split"]
        else:
            path = (
                Path("data/raw") / s["file"]
                if sid == "ORIG1"
                else R / "raw/original.txt"
            )
            assert (
                path.read_text("utf-8-sig").splitlines()[i - 1].lstrip("+") == s["text"]
            )
            if sid == "ORIG1":
                assert pre[s["id"]]["split"] == s["split"]
        if s["status"] == "AUTO_PASS":
            assert s["id"] not in accepted
            accepted[s["id"]] = s
        record(s, s["status"], "B原句", s["status"].startswith("REVIEW"))
    for r in read(B / "deferred.jsonl"):
        assert r["review_status"] == "REVIEW_REQUIRED"
        verify(r, accepted[r["original_id"]], d, "REVIEW_REQUIRED")
        record(r, r["reason"], "B错句")
    final = sum([ds[s] for s in splits], [])
    assert (
        len(final)
        == len({r["id"] for r in final})
        == len({r["text_wrong"] for r in final})
    )
    assert set(accepted) == set(r["original_id"] for r in final)
    assert ds["clean"] == [r for r in ds["validation"] if not r["events"]]
    union = {}
    for k, rs in ds.items():
        assert len(rs) == len(set(r["text_wrong"] for r in rs))
        for r in rs:
            assert r["split"] == (
                "train"
                if k.startswith("train")
                else "validation"
                if k == "clean"
                else k
            )
            verify(r, accepted[r["original_id"]], d)
            assert union.setdefault(r["id"], r) == r
    assert (
        len(ds["train_mix"]) == 600
        and sum(not r["events"] for r in ds["train_mix"]) == 90
    )
    assert {r["id"] for r in ds["train_mix"]} < {r["id"] for r in ds["train"]}
    for k in ["train_low", "train_high"]:
        assert {r["original_id"] for r in ds[k]} == {
            r["original_id"] for r in ds["train"]
        }
        assert {r["id"] for r in ds[k] if r["events"]} == {
            r["id"] for r in ds["train"] if r["events"]
        }
    assert (
        {r["id"] for r in ds["train_low"]}
        < {r["id"] for r in ds["train"]}
        < {r["id"] for r in ds["train_high"]}
    )
    blocked = {r["输入"] for r in queue}
    assert not {r["text_wrong"] for r in union.values()} & blocked
    for r in union.values():
        record(r, "AUTO_PASS", "B样本含配比实验", False)
    anchors = {e["correct"] for e in rules}
    pools = {k: ds[k] + old[k] for k in splits}
    pools["dev"] = [dict(r, original_id=r["id"]) for r in dev]
    from rapidfuzz.process import cdist

    leak = {}
    mask = re.compile("|".join(sorted(anchors, key=lambda z: (-len(z), z))))

    def columns(rows):
        texts = sorted({r[k] for r in rows for k in ("text_wrong", "text_correct")})
        return (
            {r["original_id"] for r in rows},
            texts,
            [re.sub("[^一-龥#]", "", mask.sub("#", x)) for x in texts],
        )

    groups = {k: columns(rows) for k, rows in pools.items()}
    for u, v in itertools.combinations(groups, 2):
        ia, a, aa = groups[u]
        ib, b, bb = groups[v]
        assert ia.isdisjoint(ib) and set(a).isdisjoint(b)
        top = float(cdist(a, b, scorer=ratio).max())
        shape = float(cdist(aa, bb, scorer=ratio).max())
        assert top < 82 and shape < 85, (u, v, top, shape)
        leak[u + "-" + v] = dict(
            exact=0,
            same_source=0,
            near=0,
            max_similarity=top,
            max_masked=shape,
            pairs=len(a) * len(b),
        )
    # Within each split compare across source groups, including all input/target combinations.
    regex = re.compile("|".join(sorted(anchors, key=lambda z: (-len(z), z))))
    within = {}
    for k in splits:
        texts = {
            (r["original_id"], r[f])
            for r in ds[k]
            for f in ["text_correct", "text_wrong"]
        }
        entries = sorted(
            (sid, x, re.sub("[^一-龥#]", "", regex.sub("#", x))) for sid, x in texts
        )
        for q, cut in [(1, 82), (2, 85)]:
            import numpy as np
            from rapidfuzz.process import cdist

            corpus = [a[q] for a in entries]
            ids = np.array([a[0] for a in entries])
            scores = cdist(corpus, corpus, scorer=ratio)
            scores[ids[:, None] == ids] = 0
            i, j = np.unravel_index(scores.argmax(), scores.shape)
            top = (float(scores[i, j]), entries[i][0], entries[j][0])
            assert top[0] < cut, top
            within[k + str(q)] = top
    stats = {
        k: profile(rs)
        for k, rs in dict(
            **ds, A=old["train"], dev=dev, all_B=final, all_A=sum(old.values(), [])
        ).items()
    }
    for k in splits:
        assert set(stats[k]["types"]) == v1.types and stats[k]["top"][0][1] <= 19
    stats.update(
        manual=0,
        queue=Counter(r["阶段"] for r in queue),
        status=Counter(s["status"] for s in sources),
        leak=leak,
        within=within,
        added=len(
            set(r["text_wrong"] for r in ds["train"])
            - set(r["text_wrong"] for r in old["train"])
        ),
        used_docs=len(
            {s["source_id"] for s in accepted.values() if s["source_id"] in docs}
        ),
    )
    usage = {
        k: Counter(e["rule_id"] for r in ds[k] for e in r["events"]) for k in splits
    }
    counts = sum(usage.values(), Counter())
    assert max(counts.values()) <= 19
    table(
        B / "rule_usage.csv",
        [
            dict(
                **e,
                **{k: v[e["rule_id"]] for k, v in usage.items()},
                total=counts[e["rule_id"]],
            )
            for e in rules
        ],
    )
    lines(B / "reviews.jsonl", ledger)
    table(B / "review_queue.csv", queue)
    # Optional stratified spot checks, not manual approvals.
    spot = []
    for t in sorted(v1.types) + ["clean"]:
        rows = [
            r
            for r in ds["train"]
            if t in r["error_types"] or t == "clean" and not r["events"]
        ]
        for r in sorted(rows, key=lambda r: ident(t + r["id"]))[:12]:
            if r["id"] not in spot:
                spot.append(r["id"])
                record(r, "建议抽检 " + t, "B抽检")
    table(B / "spot_check.csv", queue[sum(stats["queue"].values()) :])
    dump(B / "audit.json", stats)
    write(
        B / "SHA256SUMS.txt",
        "".join(
            f"{sha(p)}  {p.as_posix()}\n"
            for p in sorted(
                [
                    *B.glob("*.json*"),
                    *B.glob("*.csv"),
                    *(R / "raw").glob("*"),
                    R / "pairs.txt",
                    R / "build_v2.py",
                    R / "rules.py",
                    R / "audit_v2.py",
                    R / "fetch.py",
                    Path("data/SHA256SUMS.txt"),
                ]
            )
            if p.is_file()
        ),
    )
    print("verified", len(accepted), len(final), stats["queue"], within)


if __name__ == "__main__":
    main()
