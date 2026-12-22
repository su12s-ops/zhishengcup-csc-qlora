# -*- coding: utf-8 -*-
"""Second Wikimedia pass: action=parse per page (whole-article extracts were capped to 1)."""
import json
import time
import hashlib
import datetime
import random
import requests
from pathlib import Path

RUN = Path(__file__).resolve().parent
OUT = RUN / "03_collection"
SNAP = OUT / "snapshots_wiki"
LOG = OUT / "fetch_log_wikimedia.jsonl"
DOCS = OUT / "documents_wiki.jsonl"
UA = "ZhishengbeiC2/1.0 (academic corpus pilot; local contact: c2-research@example.invalid)"
S = requests.Session(); S.headers.update({"User-Agent": UA})
_last = [0.0]; _ops = [0]


def _log(rec):
    with open(LOG, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def api(host, params, sleep=1.0):
    params = dict(params, format="json", formatversion="2")
    for attempt in range(5):
        dt = time.time() - _last[0]
        if dt < sleep: time.sleep(sleep - dt)
        t0 = time.time()
        try:
            r = S.get(f"https://{host}/w/api.php", params=params, timeout=60)
            _last[0] = time.time(); _ops[0] += 1
            _log({"t": datetime.datetime.now().isoformat(timespec="seconds"), "host": host, "action": str(params.get("action", "")), "title": str(params.get("page", params.get("titles", "")))[:120], "status": r.status_code, "ms": round((time.time() - t0) * 1000), "bytes": len(r.content)})
            if r.status_code == 200: return r.json()
            if r.status_code == 429:
                time.sleep(min(max(int(r.headers.get("Retry-After", "30") or 30), 10), 120)); continue
        except Exception as e: print("ERR", e, flush=True)
        time.sleep(8 * (attempt + 1))
    raise RuntimeError("api failed")


def list_titles(host, kind, value, limit=500):
    out = []; cont = {}
    while len(out) < limit:
        p = {"action": "query"}
        if kind == "cat": p.update({"list": "categorymembers", "cmtitle": value, "cmnamespace": "0", "cmlimit": "200"})
        elif kind == "search": p.update({"list": "search", "srsearch": value, "srnamespace": "0", "srlimit": "50"})
        elif kind == "allpages": p.update({"list": "allpages", "apnamespace": "0", "aplimit": "500"})
        p.update(cont); j = api(host, p)
        key = {"cat": "categorymembers", "search": "search", "allpages": "allpages"}[kind]
        out += [x["title"] for x in j.get("query", {}).get(key, []) if isinstance(x, dict) and x.get("ns", 0) == 0]
        if "continue" in j and len(out) < limit: cont = j["continue"]
        else: break
    seen = set(); res = []
    for t in out:
        if t not in seen and not any(x in t for x in ["首页", "沙盒", ":", "Wikipedia", "Wikibooks", "Wikivoyage", "Wikinews", "Wikiversity"]):
            seen.add(t); res.append(t)
    return res[:limit]


def main():
    done = set()
    for line in DOCS.read_text(encoding="utf-8").splitlines():
        if line.strip(): done.add(json.loads(line)["title"])
    print("already", len(done), flush=True)

    wt = list_titles("zh.wikipedia.org", "cat", "Category:典范条目", 500)
    random.Random(20261217).shuffle(wt)
    nw = list_titles("zh.wikinews.org", "allpages", None, 800); random.Random(20261217).shuffle(nw)
    wb = []
    for t in ["数学 教程", "物理 教学", "化学 教学", "生物 教学", "历史 教学", "地理 教学", "语文 教学", "英语 教学", "计算机 编程", "经济学 教学", "心理学 教学", "哲学 教学"]:
        wb += list_titles("zh.wikibooks.org", "search", t, 60)
    wb = list(dict.fromkeys(wb))
    wv = []
    for t in ["旅行", "旅游 指南", "城市 景点", "美食", "住宿", "交通", "文化 历史", "自然 风光"]:
        wv += list_titles("zh.wikivoyage.org", "search", t, 50)
    wv = list(dict.fromkeys(wv))
    xu = []
    for t in ["课程 学习", "数学", "物理", "计算机", "经济学", "心理学", "语言学", "哲学"]:
        xu += list_titles("zh.wikiversity.org", "search", t, 50)
    xu = list(dict.fromkeys(xu))

    plan = [("zh.wikipedia.org", "中文维基百科", "wikipedia", wt, 45),
            ("zh.wikinews.org", "中文维基新闻", "wikinews", nw, 90),
            ("zh.wikibooks.org", "中文维基教科书", "wikibooks", wb, 60),
            ("zh.wikivoyage.org", "中文维基导游", "wikivoyage", wv, 55),
            ("zh.wikiversity.org", "中文维基学院", "wikiversity", xu, 45)]
    docf = open(DOCS, "a", encoding="utf-8")
    for host, sn, short, titles, need in plan:
        todo = [t for t in titles if t not in done][:need]
        print(short, "todo", len(todo), flush=True)
        for title in todo:
            try:
                j = api(host, {"action": "parse", "page": title, "prop": "text|revid|displaytitle|pageid", "redirects": "1", "disablelimitreport": "1"})
            except Exception as e:
                print("parse err", title, e); continue
            if "parse" not in j: continue
            p = j["parse"]; revid = p.get("revid")
            html = p.get("text", "")
            if isinstance(html, dict): html = html.get("*", "")
            if not revid or not html: continue
            rec_id = f"{short}_{revid}"
            sf = SNAP / f"{rec_id}.json"
            if not sf.exists():
                sf.write_text(json.dumps({"doc_id": rec_id, "title": p.get("title", title), "revid": revid, "html": html}, ensure_ascii=False), encoding="utf-8")
            rec = {"doc_id": rec_id, "site": host, "source_name": sn, "kind": short, "title": p.get("title", title),
                   "pageid": p.get("pageid"), "revid": revid, "rev_timestamp": p.get("timestamp"),
                   "url": f"https://{host}/wiki/" + str(p.get("title", title)).replace(" ", "_"),
                   "permalink": f"https://{host}/w/index.php?oldid={revid}",
                   "license": "CC BY 4.0" if short == "wikinews" else "CC BY-SA 4.0",
                   "license_url": "https://creativecommons.org/licenses/by/4.0/" if short == "wikinews" else "https://creativecommons.org/licenses/by-sa/4.0/",
                   "fetched_at": datetime.datetime.now().isoformat(timespec="seconds"),
                   "snapshot_path": str(sf.relative_to(RUN)).replace("\\", "/"),
                   "snapshot_sha256": hashlib.sha256(sf.read_bytes()).hexdigest(), "extract_chars": len(html)}
            docf.write(json.dumps(rec, ensure_ascii=False) + "\n"); docf.flush()
            done.add(title)
        print(short, "done", flush=True)
    docf.close()
    print("DONE total", sum(1 for _ in open(DOCS, encoding="utf-8")), "ops", _ops[0], flush=True)


if __name__ == "__main__":
    main()
