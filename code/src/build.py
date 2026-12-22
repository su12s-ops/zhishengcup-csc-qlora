from common import *
from relations import valid, py
from opencc import OpenCC
import random, re, itertools
from rapidfuzz.fuzz import ratio

conv = OpenCC("t2s")
D = Path("data")
CFG = json.loads(Path("configs/generation.json").read_text())


def clean(x, seen):
    if not 10 <= len(x) <= 80:
        return "length"
    if conv.convert(x) != x:
        return "traditional"
    if not re.fullmatch("[一-龥，、]+[。？]", x):
        return "symbol_or_fragment"
    if re.search(
        "^[，、]|[，、]{2}|[，、和或与在][。？]|(.)" + r"\1\1|因为所以|进行进行", x
    ):
        return "syntax"
    if x in seen:
        return "duplicate"
    if any(ratio(x, y) >= 82 for y in seen):
        return "similar"
    return ""


def rules():
    keep = []
    bad = []
    seen = set()
    for line in (D / "raw/lexicon.txt").read_text("utf-8-sig").splitlines():
        if line.isascii():
            t = line
            continue
        for z in line.split():
            a, b = z[: len(z) // 2], z[len(z) // 2 :]
            r = dict(
                rule_id="R" + hashlib.sha256(z.encode()).hexdigest()[:10],
                correct=a,
                wrong=b,
                error_type=t,
                source="LEX1",
                pinyin=[py(a), py(b)],
            )
            reason = ""
            if z in {
                "改善环境改进环境",
                "改进方法改善方法",
                "任务任各",
                "保护保扩",
                "提交提父",
                "管理管路",
                "变化变回",
                "选择选自",
                "内容内人",
                "提醒提信",
                "建议建与",
                "学生学森",
            }:
                reason = "ambiguity_or_style"
            elif (a, b) in seen:
                reason = "duplicate"
            elif not valid(a, b, t):
                reason = "relation_or_length"
            elif (
                z
                in "目前日前 材料材廖 结果结杲 练习练刁 时间时将 信息信心 设计设机 业务义务 资料资鸟 了解鸟解 位置位至 方式房市 计划计回 保持保出 选择选折 负责负在 生产生灿 分类分内 活动活冻 课程课呈 任务任为 管理惯例 进行进学 日期目期 服务服各 经历经理 检查险查 记录记怒".split()
            ):
                reason = "ambiguity_or_style"
            if reason:
                bad.append(
                    dict(
                        r,
                        reason=reason,
                        review_status="REVIEW_REQUIRED"
                        if reason == "ambiguity_or_style"
                        else "REJECTED",
                    )
                )
                continue
            seen.add((a, b))
            keep.append(
                dict(
                    r,
                    context_rule="只限列明原句中完整锚点，零基偏移，禁止外推",
                    allowed=[],
                    review_status="AUTO_PASS",
                )
            )
    return keep, bad


def candidates(s, rules):
    x = s["text"]
    for r in rules:
        a, b = r["correct"], r["wrong"]
        for m in re.finditer(a, x):
            j = m.start()
            if a == "工作" and x[m.end() :].startswith("人员"):
                continue
            if a == "使用" and j and x[j - 1] == "使":
                continue
            if a == "时间" and "时问" in b and x[m.end() :].startswith("题"):
                continue
            r["allowed"].append([s["id"], j])
            yield dict(
                start=j,
                end=m.end(),
                rule_id=r["rule_id"],
                error_type=r["error_type"],
                correct=a,
                wrong=b,
            )


def variants(x, opts, rng, n, cfg):
    weights = cfg["weights"]
    pool = [e for e in opts if weights[e["error_type"]] > 0]
    prior = set()
    for _ in range(n):
        for trial in range(80):
            k = rng.choice(cfg["counts"])
            es = []
            for e in sorted(
                pool, key=lambda e: rng.expovariate(weights[e["error_type"]])
            ):
                if all(e["start"] >= f["end"] or e["end"] <= f["start"] for f in es):
                    es.append(e)
                if len(es) == k:
                    break
            if len(es) < 2:
                break
            es.sort(key=lambda a: a["start"])
            w = x
            for e in es:
                w = w[: e["start"]] + e["wrong"] + w[e["end"] :]
            if w in prior or sum(a != b for a, b in zip(w, x)) > 4:
                continue
            prior.add(w)
            yield w, es
            break


def main():
    cfg = CFG
    rng = random.Random(cfg["seed"])
    ruleset, bad = rules()
    raw = []
    review = []
    groups = {}
    seen = set()
    options = {}
    for file in sorted((D / "raw").glob("*.txt")):
        if file.stem == "lexicon":
            continue
        for i, l in enumerate(file.read_text("utf-8-sig").splitlines(), 1):
            x = l.lstrip("+").strip()
            s = dict(
                id="S" + hashlib.sha256(x.encode()).hexdigest()[:12],
                text=x,
                domain=file.stem,
                file=file.name,
                line=i,
                source_id="ORIG1",
                clean=l.startswith("+"),
            )
            raw.append(s)
            reason = clean(x, seen)
            if s["domain"] == "待核":
                review.append(
                    dict(s, reason="指代不明", review_status="REVIEW_REQUIRED")
                )
                continue
            if reason:
                review.append(dict(s, reason=reason, review_status="REJECTED"))
                continue
            opts = [] if s["clean"] else list(candidates(s, ruleset))
            if not s["clean"] and not list(variants(x, opts, random.Random(7), 1, cfg)):
                for r in ruleset:
                    r["allowed"] = [m for m in r["allowed"] if m[0] != s["id"]]
                review.append(
                    dict(
                        s,
                        reason="insufficient_anchors",
                        review_status="REVIEW_REQUIRED",
                    )
                )
                continue
            seen.add(x)
            options[s["id"]] = opts
            groups.setdefault((s["domain"], s["clean"]), []).append(s)
    datasets = {k: [] for k in ["train", "validation", "holdout"]}
    accepted = []
    for (_, copy), g in groups.items():
        rng.shuffle(g)
        g.sort(key=lambda s: len(s["text"]))
        for i, s in enumerate(g):
            split = (
                ["train", "validation", "holdout"]
                if copy
                else ["train", "validation", "train", "train", "holdout", "train"]
            )[i % (3 if copy else 6)]
            if i // (3 if copy else 6) % 2 and split != "train":
                split = "validation" if split == "holdout" else "holdout"
            # Keep the long tail represented even in an incomplete final block.
            if not copy and len(g) % 6 == 4 and len(g) >= 10:
                if i == len(g) - 2:
                    split = "holdout"
                elif i == len(g) - 9:
                    split = "train"
            sid = s["id"]
            x = s["text"]
            accepted.append(dict(s, split=split, review_status="AUTO_PASS"))
            pairs = list(
                variants(
                    x,
                    options[sid],
                    rng,
                    cfg["train_variants"] if split == "train" else 1,
                    cfg,
                )
            )
            if copy or split == "train" and i % cfg["train_copy_every"] == 0:
                pairs.append((x, []))
            for j, (w, es) in enumerate(pairs):
                diff = sum(a != b for a, b in zip(w, x))
                datasets[split].append(
                    dict(
                        id=f"{sid}-{j}",
                        text_wrong=w,
                        text_correct=x,
                        original_id=sid,
                        source_id="ORIG1",
                        domain=s["domain"],
                        split=split,
                        events=es,
                        event_count=len(es),
                        char_diff=diff,
                        error_types=[e["error_type"] for e in es],
                        difficulty="copy"
                        if not es
                        else "hard"
                        if len(es) >= 3
                        or any(e["error_type"] in ("word", "ime") for e in es)
                        else "basic",
                        method="anchor" if es else "identity",
                        seed=cfg["seed"],
                        version=cfg["version"],
                        review_status="AUTO_PASS",
                    )
                )
    lines(D / "generated/sources.jsonl", raw)
    lines(D / "cleaned/accepted.jsonl", accepted)
    lines(D / "rejected/sentences.jsonl", review)
    lines(D / "rejected/rules.jsonl", bad)
    lines(D / "dictionaries/confusions.jsonl", [r for r in ruleset if r["allowed"]])
    lines(D / "dictionaries/unused.jsonl", [r for r in ruleset if not r["allowed"]])
    for k, rows in datasets.items():
        rng.shuffle(rows)
        lines(D / k / (k + ".jsonl"), rows)
        if k == "validation":
            lines(D / k / "clean.jsonl", [r for r in rows if not r["events"]])
        print(
            k,
            len(rows),
            sum(not r["events"] for r in rows),
            set(t for r in rows for t in r["error_types"]),
        )
    print("review", [(r["text"], r["reason"]) for r in review])


if __name__ == "__main__":
    main()
