# -*- coding: utf-8 -*-
"""Turn snapshots into clean candidate sentences (C2 stage 3).

Writes 03_collection/candidates_all.jsonl and 04_extract_stats.json.
"""
import json
import re
import hashlib
import collections
from pathlib import Path
from lxml import html as LH

RUN = Path(__file__).resolve().parent
OUT = RUN / "03_collection"
CAND = OUT / "candidates_all.jsonl"
STATS = RUN / "04_extract_stats.json"

ALLOWED = re.compile(r"^[\u4e00-\u9fff]+(?:[，、][\u4e00-\u9fff]+)*[。？！]$")
_TRAD = set()
_tf = Path(__import__("opencc").__file__).parent.joinpath(r"dictionary\TSCharacters.txt")
for _line in _tf.read_text(encoding="utf-8").splitlines():
    _p = _line.split("\t")
    if len(_p) >= 2 and _p[0] not in _p[1]:
        _TRAD.update(_p[0])
TRAD = _TRAD
BAD = re.compile(r"维基|参考文献|参见|编辑|目录|本章|本节|本页|上述|下述|如下|以下|以上|附表|附件|表格|点击|页面|条目|百度|翻译|校对|存盘|存档|引用|来源|https|www|ISBN|ISSN")
BAD_END = ("等等。", "等。", "如下。", "如下：")
ALLOWENDS = ("。", "？", "！")


def clean_ws(s):
    return re.sub(r"\s+", "", s.replace("\u3000", " ")).strip()


def paras_from_wiki(rec):
    p = RUN / rec["snapshot_path"]
    snap = json.loads(p.read_text(encoding="utf-8"))
    if "html" in snap:
        doc = LH.fromstring(snap["html"])
        for n in doc.xpath("//sup|//style|//script|//noscript|//table|//div[contains(@class,'mw-editsection')]"):
            n.drop_tree()
        ps = doc.xpath('//div[contains(@class,"mw-parser-output")]/p')
        return [x.text_content() for x in ps]
    return [x for x in snap.get("extract", "").split("\n") if x.strip()]


def paras_from_web(rec):
    p = RUN / rec["snapshot_path"]
    doc = LH.fromstring(p.read_bytes())
    kind = rec["kind"]
    if kind == "python_docs":
        for n in doc.xpath("//script|//style|//div[contains(@class,'highlight')]"):
            n.drop_tree()
        ps = doc.xpath('//div[contains(@class,"body")]//p')
    elif kind == "mdn":
        for n in doc.xpath("//script|//style|//pre|//code"):
            n.drop_tree()
        ps = doc.xpath("//article//p")
        if not ps: ps = doc.xpath("//main//p")
    elif kind == "who":
        for n in doc.xpath("//script|//style|//noscript"):
            n.drop_tree()
        ps = doc.xpath("//article//p")
        if not ps: ps = doc.xpath("//p")
    elif kind == "gongbao":
        ps = doc.xpath('//*[@id="UCAP-CONTENT"]//p')
    else:
        ps = []
    return [x.text_content() for x in ps]


def main():
    docs = []
    for f in ["documents_wiki.jsonl", "documents_web.jsonl"]:
        p = OUT / f
        if p.exists():
            docs += [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    seen = set()
    stats = collections.defaultdict(lambda: {"docs": 0, "paras": 0, "pieces": 0, "accepted": 0})
    rej = collections.Counter()
    out = []
    for rec in docs:
        kind = rec.get("kind")
        try:
            paras = paras_from_wiki(rec) if kind in ("wikipedia", "wikinews", "wikibooks", "wikivoyage", "wikiversity") else paras_from_web(rec)
        except Exception as e:
            print("ERR", rec.get("doc_id"), e); continue
        stats[kind]["docs"] += 1
        stats[kind]["paras"] += len(paras)
        for pi, par in enumerate(paras):
            par = clean_ws(par)
            if len(par) < 10: continue
            pieces = re.split(r"(?<=[。！？])", par)
            for si, s in enumerate(pieces):
                s = s.strip()
                if not s: continue
                stats[kind]["pieces"] += 1
                if not (10 <= len(s) <= 80): rej["length"] += 1; continue
                if not ALLOWED.fullmatch(s): rej["charset"] += 1; continue
                if any(ch in TRAD for ch in s): rej["trad"] += 1; continue
                if BAD.search(s): rej["badword"] += 1; continue
                if s.endswith(("等等。", "等。", "如下。")): rej["badend"] += 1; continue
                h = hashlib.sha256(s.encode()).hexdigest()[:16]
                if s in seen: rej["exact_dup"] += 1; continue
                seen.add(s)
                stats[kind]["accepted"] += 1
                out.append({"cid": h, "text": s, "doc_id": rec["doc_id"], "kind": kind,
                            "title": rec.get("title"), "para": pi, "sent": si,
                            "snapshot_sha256": rec.get("snapshot_sha256"), "url": rec.get("url")})
    CAND.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    STATS.write_text(json.dumps({"stats": stats, "rejects": rej}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"stats": stats, "rejects": rej}, ensure_ascii=False))
    # length hist by kind
    lens = collections.defaultdict(collections.Counter)
    for x in out:
        b = min(7, max(0, (len(x["text"]) - 10) // 10))
        lens[x["kind"]][f"{10+10*b}-{19+10*b}"] += 1
    print(json.dumps({k: dict(v) for k, v in lens.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
