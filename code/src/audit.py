"""No imports from the generator. Fail closed on any invariant violation."""

from common import *
from collections import Counter, defaultdict
from rapidfuzz.fuzz import ratio
from pypinyin import pinyin, Style
import itertools, re, statistics

if not __debug__:
    raise RuntimeError("Audit requires assertions enabled. Remove -O.")
D = Path("data")
types = {"homophone", "initial", "near", "shape", "word", "ime"}


def check(r, source, rules):
    x, y = r["text_wrong"], r["text_correct"]
    assert r["original_id"] == source["id"] and r["id"].startswith(source["id"] + "-")
    assert (
        r["source_id"] == source["source_id"] == "ORIG1"
        and r["domain"] == source["domain"]
    )
    assert (
        r["review_status"] == source["review_status"] == "AUTO_PASS"
        and r["split"] == source["split"]
    )
    assert (
        r["version"] == "v1.0"
        and r["seed"] == 20261216
        and r["difficulty"] in ("copy", "basic", "hard")
    )
    assert y == source["text"] and len(x) == len(y) and 10 <= len(x) <= 80
    assert re.fullmatch("[一-龥，、]+[。？]", x)
    changes = {i for i, (a, b) in enumerate(zip(x, y)) if a != b}
    assert all(re.fullmatch("[一-龥]{2}", x[i] + y[i]) for i in changes)
    for m in re.finditer(
        "[一二三四五六七八九十两百千万亿零〇0-9]+(?:分钟|小时|千克|公里|米|天|月|年|个|次|台|周|日|层|种|项|批|份|只|件|枚|张|家|段|组|门|套|位)?",
        y,
    ):
        assert x[m.start() : m.end()] == m.group()
    es = r["events"]
    assert len(es) == r["event_count"] and len(changes) == r["char_diff"] <= 4
    assert r["error_types"] == [e["error_type"] for e in es]
    assert (not changes and not es and r["method"] == "identity") or (
        changes and 2 <= len(es) <= 4 and r["method"] == "anchor"
    )
    rebuilt = list(x)
    occupied = set()
    for e in es:
        l, h = e["start"], e["end"]
        assert 0 <= l < h <= len(x) and occupied.isdisjoint(range(l, h))
        occupied.update(range(l, h))
        rule = rules[e["rule_id"]]
        assert [source["id"], l] in rule["allowed"]
        assert rule["error_type"] == e["error_type"] in types
        assert (
            x[l:h] == e["wrong"] == rule["wrong"]
            and y[l:h] == e["correct"] == rule["correct"]
            and x[l:h] != y[l:h]
        )
        rebuilt[l:h] = e["correct"]
    assert "".join(rebuilt) == y


def leakage(groups, anchors):
    findings = {}
    pattern = re.compile("|".join(sorted(anchors, key=lambda a: (-len(a), a))))

    def skeleton(x):
        return re.sub("[^一-龥#]", "", pattern.sub("#", x))

    for a, b in itertools.combinations(groups, 2):
        A, B = groups[a], groups[b]
        assert {r["original_id"] for r in A}.isdisjoint({r["original_id"] for r in B})

        def texts(rs):
            return {r[k] for r in rs for k in ("text_wrong", "text_correct")}

        u, v = texts(A), texts(B)
        assert u.isdisjoint(v)
        top = max((ratio(x, y), x, y) for x in sorted(u) for y in sorted(v))
        shape = max(
            (ratio(x, y), x, y)
            for x in sorted(set(map(skeleton, u)))
            for y in sorted(set(map(skeleton, v)))
        )
        assert top[0] < 82 and shape[0] < 85, (a, b, top, shape)
        findings[a + "-" + b] = dict(
            exact=0,
            same_source=0,
            near=0,
            max_similarity=top[0],
            max_masked=shape[0],
            pairs=len(u) * len(v),
        )
    return findings


def summary(rows):
    lens = list(map(lambda r: len(r["text_correct"]), rows))
    return dict(
        n=len(rows),
        sources=len(set(r["original_id"] for r in rows)),
        clean=sum(not r["events"] for r in rows),
        length=[min(lens), round(statistics.mean(lens), 2), max(lens)],
        length_hist=Counter(lens),
        events=Counter(r["event_count"] for r in rows),
        diff=Counter(r["char_diff"] for r in rows),
        types=Counter(t for r in rows for t in r["error_types"]),
        domains=Counter(r["domain"] for r in rows),
        difficulty=Counter(r["difficulty"] for r in rows),
        source=Counter(r["source_id"] for r in rows),
        status=Counter(r["review_status"] for r in rows),
    )


def main():
    raw = read(D / "generated/sources.jsonl")
    clean = read(D / "cleaned/accepted.jsonl")
    rejected = read(D / "rejected/sentences.jsonl")
    sources = {r["id"]: r for r in clean}
    for s in raw:
        assert (D / "raw" / s["file"]).read_text("utf-8-sig").splitlines()[
            s["line"] - 1
        ].lstrip("+") == s["text"]
    assert len(raw) == len(sources) + len(rejected) and not set(sources).intersection(
        s["id"] for s in rejected
    )
    d = read(D / "dictionaries/confusions.jsonl")
    rules = {r["rule_id"]: r for r in d}
    assert len(rules) == len(d) == len({(r["correct"], r["wrong"]) for r in d})
    for r in d:
        a, b = r["correct"], r["wrong"]
        t = r["error_type"]
        assert (
            a != b
            and len(a) == len(b)
            and r["allowed"]
            and t in types
            and r["review_status"] == "AUTO_PASS"
        )
        for sid, j in r["allowed"]:
            assert sources[sid]["text"].startswith(a, j)

        def sounds(x, style):
            return [z[0] for z in pinyin(x, style=style)]

        if t == "homophone":
            assert sounds(a, Style.TONE) == sounds(b, Style.TONE)
        if t == "ime":
            assert sounds(a, Style.NORMAL) == sounds(b, Style.NORMAL)
        if t == "initial":
            assert sounds(a, Style.FIRST_LETTER) == sounds(
                b, Style.FIRST_LETTER
            ) and sounds(a, Style.NORMAL) != sounds(b, Style.NORMAL)
        if t == "near":
            assert sounds(a, Style.NORMAL) != sounds(b, Style.NORMAL)
            for x, y in zip(sounds(a, Style.NORMAL), sounds(b, Style.NORMAL)):
                if x == y:
                    continue
                assert any(
                    x.replace(u, v) == y or y.replace(u, v) == x
                    for u, v in [
                        ("ng", "n"),
                        ("zh", "z"),
                        ("ch", "c"),
                        ("sh", "s"),
                        ("l", "n"),
                        ("f", "h"),
                    ]
                ), (a, b, x, y)
        if t == "shape":
            assert (
                "".join(x + y for x, y in zip(a, b) if x != y)
                in "已己 己已 未末 末未 间问 问间 材村 录绿 备各 发友 建健 择译 理埋 因困 请情 目日 验脸 作昨 用甩 明朋 响晌 格恪 计汁 论伦 准淮 术木 品晶 场扬 助肋 法去 程呈 训川 责贵 量里".split()
            )
        if t == "word":
            assert (
                len(a) >= 4
                and a
                in "依法行使权利 必须提交 必须提供 生活必需品 采取措施 反映问题 作出反应 寻物启事 招聘启事 获得启示 克服困难 提高质量 降低成本 提出建议 提供帮助 履行义务 发挥作用 截至目前 截止日期 登录系统 签订合同 部署工作 采取行动".split()
            )
    groups = {}
    allrows = []
    for k in ["train", "validation", "holdout"]:
        p = D / k / (k + ".jsonl")
        rows = read(p)
        groups[k] = rows
        assert official.read_dataset(p)[1]
        for r in rows:
            assert k == r["split"]
            check(r, sources[r["original_id"]], rules)
        assert set(summary(rows)["types"]) == types and 0 < summary(rows)[
            "clean"
        ] < len(rows)
        allrows.extend(rows)
    assert read(D / "validation/clean.jsonl") == [
        r for r in groups["validation"] if not r["events"]
    ]
    assert (
        len(allrows)
        == len({r["id"] for r in allrows})
        == len({r["text_wrong"] for r in allrows})
    )
    assert set(sources) == {r["original_id"] for r in allrows}
    stats = {k: summary(v) for k, v in groups.items()}
    groups["dev"] = [dict(r, original_id=r["id"]) for r in read(KIT / "dev.jsonl")]
    assert all(
        max(map(lambda r: len(r["text_correct"]), rows)) > 45
        for rows in groups.values()
    )
    leak = leakage(groups, {r["correct"] for r in d})
    c = Counter("".join(s["text"] for s in clean))
    report = dict(
        version="v1.0",
        raw=len(raw),
        eligible=len(clean),
        excluded=Counter(r["reason"] for r in rejected),
        auto_rate=len(clean) / len(raw),
        manual=0,
        generated=len(allrows),
        failed_final=0,
        duplicate_input=0,
        repeated_targets=len(allrows) - len(clean),
        distinct_chars=len(c),
        singletons=sum(v == 1 for v in c.values()),
        top50_share=sum(n for _, n in c.most_common(50)) / c.total(),
        splits=stats,
        total=summary(allrows),
        leakage=leak,
    )
    bad = read(D / "rejected/rules.jsonl")
    dump(
        D / "dictionaries/quality.json",
        dict(
            active=len(d),
            types=Counter(r["error_type"] for r in d),
            unused=len(read(D / "dictionaries/unused.jsonl")),
            excluded=Counter(r["reason"] for r in bad),
            status=Counter(r["review_status"] for r in bad),
        ),
    )
    dump("reports/audit.json", report)
    for k in ["train", "validation", "holdout"]:
        p = D / k / (k + ".jsonl")
        dump(
            p.with_suffix(".version.json"),
            dict(
                version="v1.0",
                sha256=sha(p),
                generation=sha("configs/generation.json"),
                code=sha("src/build.py"),
            ),
        )
    write(
        D / "SHA256SUMS.txt",
        "".join(
            f"{sha(p)}  {p.as_posix()}\n"
            for p in sorted(D.rglob("*"))
            if p.is_file() and p.name != "SHA256SUMS.txt"
        ),
    )
    print(report["total"], leak)


if __name__ == "__main__":
    main()
