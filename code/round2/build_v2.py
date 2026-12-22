"""Run from the project root. No dev input. Only the independent audit reads dev."""

import sys, json, random, re, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from rapidfuzz.fuzz import ratio
from opencc import OpenCC

sys.path.insert(0, "src")
from common import read, lines, table, dump
from rules import R, sound

B = R / "B"
seed = 88731


def key(x):
    return hashlib.sha256(x.encode()).hexdigest()[:12]


def load():
    result = []
    register = []
    for f in sorted((R / "raw").glob("G*.json")):
        doc = json.loads(f.read_text("utf8"))
        ps = doc.pop("paragraphs")
        register.append(
            dict(
                **doc,
                license="著作权法第五条第一项，仅用行政文件正文",
                method="公报正文单段抽取，去空白与条号，保留段号",
                candidates=len(ps),
            )
        )
        for p in ps:
            result.append(
                dict(
                    source_id=doc["source_id"],
                    domain=doc["domain"],
                    line=p["p"],
                    text=p["text"],
                )
            )
    for sid, title, path, n in [
        ("ORIG1", "一期原创", "data/raw", 274),
        (
            "ORIG2",
            "二期原创",
            "round2/raw/original.txt",
            len(
                [
                    t
                    for t in (R / "raw/original.txt").read_text("utf8").splitlines()
                    if not t.startswith("#")
                ]
            ),
        ),
    ]:
        register.append(
            dict(
                source_id=sid,
                title=title,
                url=path,
                domain="多域",
                html_sha256="",
                license="为本项目生成，限本队赛用，未鉴定独占性",
                method="AI逐句撰写",
                candidates=n,
            )
        )
    table(B / "sources.csv", register)
    for i, t in enumerate((R / "raw/original.txt").read_text("utf8").splitlines(), 1):
        if t.startswith("#"):
            domain = t[1:]
        else:
            result.append(dict(source_id="ORIG2", domain=domain, line=i, text=t))
    for s in read("data/cleaned/accepted.jsonl"):
        result.append(
            {k: s[k] for k in ["source_id", "domain", "line", "text", "file", "split"]}
        )
    for s in result:
        s["id"] = "S" + key(s["text"])
    return result


def rules():
    for l in (R / "pairs.txt").read_text("utf8").splitlines():
        if not l.strip():
            continue
        t, *pairs = l.split()
        for pair in pairs:
            a, b = pair.split(">")
            assert len(a) == len(b) and sound(t, a, b), pair
            yield dict(rule_id="P" + key(pair), correct=a, wrong=b, error_type=t)


def options(s, d):
    x = s["text"]
    hits = []
    for r in d:
        a = r["correct"]
        if x.count(a) != 1 or r["wrong"] in x:
            continue
        i = x.index(a)
        if r["error_type"] == "initial":
            anchors = "机场运营 机场管理 管理机构 金融机构 监督管理 建立健全 环境保护 消费者保护 负责人 负责组织 工程建设 技术人员 技术服务 技术标准 组织开展 生态环境 中小企业 国家标准 承担责任 签订合同 培训班 资源管理 维护保养 设计方案 风险评估 小额贷款 办理手续 审核材料 农村公路 法律法规 说明书 信息披露 信息安全 个人信息 信息系统 工作人员 政务数据 交易所 交易市场 交易规则 交易系统 基金管理 管理办法 管理部门 管理工作 管理制度 有关规定 相关规定 按照规定 有限公司 上市公司 信托公司 期货公司 服务质量 服务平台 生产经营 安全生产 会议记录 联系方式 检查结果 工程质量 建设工程 工程项目".split()
            if not any(
                a in z and x.startswith(z, i - z.index(a)) and i >= z.index(a)
                for z in anchors
            ):
                continue
        if a == "及其" and (not i or x[i - 1] in "涉以" or x[i + 2 : i + 3] == "他"):
            continue
        if a == "制定" and not re.search(
            "制定(计划|标准|制度|规划|方案|办法|相关|具体|相应|管理|政策|年度|应急|全国|国家)",
            x,
        ):
            continue
        if a == "必须" and x[i + 2 : i + 3] in "的品":
            continue
        if (
            a
            in [
                "实施",
                "经营",
                "申请",
                "研究",
                "管理",
                "处理",
                "任务",
                "方式",
                "项目",
                "通知",
                "权益",
                "指导",
                "评价",
                "机制",
                "风险",
                "支付",
                "执行",
                "贷款",
                "位置",
                "结果",
                "提醒",
                "意见",
                "主管",
                "银行",
                "电子",
                "信息",
            ]
            and r["error_type"] == "ime"
            and not re.search(
                "管理|规定|数据|机构|工作|服务|业务|运营|系统|部门|技术|文件|提交|验证|登录|建设|研究|资金|企业|金融|人员|报告|评估|质量|市场|检查|信息|会议|项目|培训|保护|程序|商品|政府|设备|活动|监管|风险|消费者|备案|登记|意见|办理|服务|合同|调查|行业|材料|银行|经营|法律|组织",
                x,
            )
        ):
            continue
        hits.append(dict(**r, start=i, end=i + len(a)))
    return hits


def generate():
    B.mkdir(exist_ok=True)
    rng = random.Random(seed)
    conv = OpenCC("t2s")
    raw = load()
    old_wrong = {
        r["text_wrong"]
        for k in ("train", "validation", "holdout")
        for r in read(f"data/{k}/{k}.jsonl")
        if r["events"]
    }
    d = list(rules())
    lines(B / "rules.jsonl", d)
    used = Counter()
    tags = Counter()
    counts = Counter()
    source_log = []
    ok = []
    kept = []
    # Preserve A group assignments, split new administrative documents as whole units.
    validation = {
        "G060",
        "G028",
        "G057",
        "G084",
        "G078",
        "G119",
        "G017",
        "G047",
        "G043",
    }
    holdout = {"G010", "G063", "G088", "G092", "G061", "G033", "G096", "G015"}

    def rank(s):
        x = s["text"]
        return (
            s["source_id"].startswith("G"),
            "应当" in x,
            not 40 <= len(x) <= 70,
            rng.random(),
        )

    for s in sorted(raw, key=rank):
        x = s["text"]
        sid = s["source_id"]
        split = s.get("split")
        if sid.startswith("G"):
            split = (
                "validation"
                if sid in validation
                else "holdout"
                if sid in holdout
                else "train"
            )
        elif not split:
            split = rng.choices(["train", "validation", "holdout"], [76, 15, 9])[0]
        s["split"] = split
        reason = ""
        if (
            not re.fullmatch("[一-龥，、]{9,79}[。？]", x)
            or conv.convert(x) != x
            or re.search(
                "^(对于前|该|上述|其中|鼓励其|当事人对此)|另行制定|本办法|另有规定|本规定|前述|本细则|本条例|本条|本章|另行规定|^由(?!于)|第一款|前款|[，、]{2}|上述|该货位|本次评审|本地规定|该企业|该组织|前两|前一|该单位|该等|该项目|该规定|该部门|^对上述|^(应当|应及时|不得|可以)|前项|[该此]项|^是指|本渠道|本行业|该机构|本通知|另行确定|本项目|如下|[，、]。|习近平|党和国家|本企业|其余|以上情形|所称|本公司|该公司|前条|下同|另有约定|另行发布|本规则|本方案|该项|本地区|本系统|本行|^各有关|项目承担单位应当按照任务书",
                x,
            )
        ):
            reason = "REVIEW_语境或书写"
        elif any(ratio(x, y) >= 72 for y in kept):
            reason = "REVIEW_近重复"
        elif sid.startswith("G") and (
            counts[sid] >= 24
            or ("应当" in x and counts["应当"] >= 235)
            or counts[x[:6]] >= 4
        ):
            reason = "DROP_文体限额"
        if reason:
            source_log.append(dict(**s, status=reason))
            continue
        counts[sid] += 1
        counts["应当"] += int("应当" in x)
        counts[x[:6]] += 1
        kept.append(x)
        source_log.append(dict(**s, status="AUTO_PASS"))
        ok.append((s, options(s, d)))
    lines(B / "source_audit.jsonl", source_log)
    rng.shuffle(ok)

    def sample(s, es, n):
        y = x = s["text"]
        es = sorted(es, key=lambda e: e["start"])
        for e in es:
            x = x[: e["start"]] + e["wrong"] + x[e["end"] :]
        return dict(
            id=s["id"] + "-B" + str(n),
            original_id=s["id"],
            source_id=s["source_id"],
            domain=s["domain"],
            split=s["split"],
            version="v2.0",
            seed=seed,
            review_status="AUTO_PASS",
            method="anchor" if es else "identity",
            text_wrong=x,
            text_correct=y,
            events=es,
            event_count=len(es),
            char_diff=sum(u != v for u, v in zip(x, y)),
            error_types=[e["error_type"] for e in es],
        )

    deferred = []

    def ambiguous(r):
        x = r["text_wrong"]
        # A second, contextual pass after composing the events.
        for e in r["events"]:
            w = e["wrong"]
            if w in {
                "交流",
                "建立健壮",
                "开办监测",
                "开展义务",
                "气动",
                "商场",
                "分类",
                "备注",
            }:
                return w + "可能形成另一种搭配，需判断语义"
            if w == "机车" and not re.search(
                "飞机|机场|机坪|跑道|航班|空中|航空|塔台|备降", x
            ):
                return "缺乏航空语境，机车也可能成立"
            if w == "工厂" and not re.search("铁路|水利|施工|勘察", x):
                return "工厂和工程均可能成立"
            if w == "公示" and "上市公示" in x:
                return "上市公示可能是有效短语"
            if w == "惯例" and re.search(
                "自律惯例|惯例要求|惯例需要|惯例相关|重点惯例", x
            ):
                return "惯例可作名词，需核对管理义"
            if w == "事实" and re.search("事实信息|事实实|评价事实", x):
                return "事实可能作名词或产生重复"
            if w == "出力" and re.search("应当及时出力|按规定出力", x):
                return "出力可以表付出劳动"
            if w == "响应的" and "相应的" in r["text_correct"] and "与" in x:
                return "响应和相应需核对指向"
        return ""

    for split in ["validation", "holdout", "train"]:
        group = [(s, h) for s, h in ok if s["split"] == split]
        out = []
        old = set()
        copies = []
        for j in range(2 if split == "train" else 1):
            for i, (s, h) in enumerate(group):
                if split != "train" and i < len(group) * (
                    0.36 if split == "validation" else 0.2
                ):
                    continue

                def priority(e):
                    t = e["error_type"]
                    w = dict(
                        word=0,
                        homophone=1.45,
                        shape=1,
                        near=0.95,
                        ime=0.86,
                        initial=0.58,
                    )[t]
                    return (
                        (tags[t] / w if w else -1)
                        + used[e["rule_id"]] * 4
                        + rng.random() * 14
                    )

                es = []
                budget = 0
                aim = rng.choices([2, 3, 4], [46, 40, 14])[0]
                for e in sorted(h, key=priority):
                    t = e["error_type"]
                    n = sum(u != v for u, v in zip(e["wrong"], e["correct"]))
                    if (
                        budget + n > 4
                        or used[e["rule_id"]] >= 19
                        or (i, e["rule_id"]) in old
                    ):
                        continue
                    if t in ["initial", "ime"] and any(
                        b["error_type"] in ["initial", "ime"] for b in es
                    ):
                        continue
                    if any(
                        e["start"] < b["end"] + 1
                        and b["start"] < e["end"] + 1
                        or (t == b["error_type"] and t != "homophone")
                        for b in es
                    ):
                        continue
                    es.append(e)
                    budget += n
                    if len(es) >= aim:
                        break
                if len(es) < 2:
                    continue
                r = sample(s, es, j + 1)
                if r["text_wrong"] in old_wrong:
                    continue
                if any(
                    r["text_wrong"] == a["text_wrong"]
                    or r["text_correct"] == a["text_correct"]
                    and {e["start"] for e in es} == {e["start"] for e in a["events"]}
                    for a in out
                ):
                    continue
                out.append(r)
                for e in es:
                    tags[e["error_type"]] += 1
                    used[e["rule_id"]] += 1
                    old.add((i, e["rule_id"]))
        keep = []
        for r in out:
            why = ambiguous(r)
            if why:
                deferred.append(dict(r, review_status="REVIEW_REQUIRED", reason=why))
            else:
                keep.append(r)
        out = keep
        have = {r["original_id"] for r in out}
        copies = sorted(
            [sample(s, [], 0) for s, h in group], key=lambda r: r["original_id"] in have
        )
        if split == "train":
            for name, v in [("train_low", 0.10), ("train_high", 0.25), ("train", 0.15)]:
                rows = out + copies[: round(len(out) * v / (1 - v))]
                rng.shuffle(rows)
                lines(B / (name + ".jsonl"), rows)
        else:
            rows = out + [r for r in copies if r["original_id"] not in have]
            rng.shuffle(rows)
            lines(B / (split + ".jsonl"), rows)
            if split == "validation":
                lines(B / "clean.jsonl", [r for r in rows if not r["events"]])
        print(
            split,
            len(group),
            len(rows),
            len(have),
            Counter(t for r in rows for t in r["error_types"]),
            Counter(r["event_count"] for r in rows),
            Counter(
                r["source_id"][:4] for r in rows if not r["source_id"].startswith("G")
            ),
        )
    lines(B / "deferred.jsonl", deferred)
    # Optional register sensitivity run. Subset only, preserve all AI-written train examples.
    base = read(B / "train.jsonl")
    mix = [r for r in base if r["source_id"].startswith("O")]
    markers = re.compile(
        "应当|不得|依法|行政|主管部门|有关部门|监管|监督管理|条例|人民政府|国家规定|法律法规"
    )
    chosen = set()
    for clean, goal in [(False, 510), (True, 90)]:
        need = goal - sum((not r["events"]) == clean for r in mix)
        candidates = [
            r
            for r in base
            if (not r["events"]) == clean
            and r["source_id"].startswith("G")
            and 40 <= len(r["text_correct"]) <= 70
        ]
        for r in sorted(
            candidates,
            key=lambda r: (bool(markers.search(r["text_correct"])), key(r["id"])),
        ):
            if need <= 0:
                break
            if r["original_id"] in chosen:
                continue
            chosen.add(r["original_id"])
            mix.append(r)
            need -= 1
        assert need == 0
    rng.shuffle(mix)
    lines(B / "train_mix.jsonl", mix)
    print(counts["应当"], len(ok), len(raw), len(d))


if __name__ == "__main__":
    generate()
