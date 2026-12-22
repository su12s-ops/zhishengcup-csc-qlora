# -*- coding: utf-8 -*-
"""C2 Wikimedia 多项目试采：取固定 oldid 的 extracts 文本并保存快照。

用法： python -B 03_collect_wikimedia.py
输出： 03_collection/snapshots_wiki/*.json, documents_wiki.jsonl, fetch_log_wikimedia.jsonl
"""
import json
import time
import hashlib
import datetime
import requests
from pathlib import Path

RUN = Path(__file__).resolve().parent
OUT = RUN / "03_collection"
SNAP = OUT / "snapshots_wiki"
SNAP.mkdir(parents=True, exist_ok=True)
LOG = OUT / "fetch_log_wikimedia.jsonl"
DOCS = OUT / "documents_wiki.jsonl"

UA = "ZhishengbeiC2/1.0 (academic corpus pilot; local contact: c2-research@example.invalid)"
S = requests.Session()
S.headers.update({"User-Agent": UA})
_last = [0.0]
_ops = [0]


def _log(rec):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def api(host, params, sleep=1.2):
    """GET api with polite sleep and retry for 429."""
    params = dict(params, format="json", formatversion="2")
    for attempt in range(5):
        dt = time.time() - _last[0]
        if dt < sleep:
            time.sleep(sleep - dt)
        url = f"https://{host}/w/api.php"
        t0 = time.time()
        try:
            r = S.get(url, params=params, timeout=60)
            _last[0] = time.time()
            _ops[0] += 1
            _log({"t": datetime.datetime.now().isoformat(timespec="seconds"), "host": host, "params": {k: str(v)[:200] for k, v in params.items()}, "status": r.status_code, "ms": round((time.time() - t0) * 1000), "bytes": len(r.content)})
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", "30") or 30)
                print("429 sleep", wait, flush=True)
                time.sleep(min(max(wait, 10), 120))
                continue
        except Exception as e:
            print("ERR", host, str(e)[:120], flush=True)
        time.sleep(10 * (attempt + 1))
    raise RuntimeError("api failed " + host)


def list_titles(host, kind, value, limit=500):
    out = []
    cont = {}
    while len(out) < limit:
        p = {"action": "query"}
        if kind == "cat":
            p.update({"list": "categorymembers", "cmtitle": value, "cmnamespace": "0", "cmlimit": "200"})
        elif kind == "search":
            p.update({"list": "search", "srsearch": value, "srnamespace": "0", "srlimit": "50"})
        elif kind == "allpages":
            p.update({"list": "allpages", "apnamespace": "0", "aplimit": "500"})
        p.update(cont)
        j = api(host, p)
        items = j.get("query", {}).get("categorymembers" if kind == "cat" else "search" if kind == "search" else "allpages", [])
        out.extend(x["title"] for x in items if x.get("ns", 0) == 0 if isinstance(x, dict))
        if "continue" in j and len(out) < limit:
            cont = j["continue"]
        else:
            break
    # dedupe preserve order
    seen = set(); res = []
    for t in out:
        if t not in seen and "首页" not in t and "沙盒" not in t and ":" not in t and "Wikipedia" not in t and "Wikibooks" not in t and "Wikivoyage" not in t and "Wikinews" not in t and "Wikiversity" not in t:
            seen.add(t); res.append(t)
    return res[:limit]


def fetch_batch(host, titles):
    """Fetch extracts for up to 20 titles."""
    p = {"action": "query", "titles": "|".join(titles), "prop": "revisions|extracts", "rvprop": "ids|timestamp", "explaintext": "1", "exlimit": "20", "redirects": "1"}
    j = api(host, p)
    pages = j.get("query", {}).get("pages", [])
    return pages


def main():
    if OUT.joinpath("documents_wiki.jsonl").exists():
        print("documents_wiki exists; skip")
        return
    plan = []
    # Wikipedia featured articles (categorymembers) - take first 100 after shuffle deterministic
    wt = list_titles("zh.wikipedia.org", "cat", "Category:典范条目", 500)
    import random
    random.Random(20261217).shuffle(wt)
    plan.append(("zh.wikipedia.org", "中文维基百科", "wikipedia", wt[:90]))
    # Wikinews: allpages first 800, shuffle, take 300
    nw = list_titles("zh.wikinews.org", "allpages", None, 800)
    random.Random(20261217).shuffle(nw)
    plan.append(("zh.wikinews.org", "中文维基新闻", "wikinews", nw[:300]))
    # Wikibooks search terms
    wb_terms = ["数学 教程", "物理 教学", "化学 教学", "生物 教学", "历史 教学", "地理 教学", "语文 教学", "英语 教学", "计算机 编程", "经济学 教学", "心理学 教学", "哲学 教学"]
    wb = []
    for t in wb_terms:
        wb += list_titles("zh.wikibooks.org", "search", t, 60)
    wb = list(dict.fromkeys(wb))
    plan.append(("zh.wikibooks.org", "中文维基教科书", "wikibooks", wb[:240]))
    # Wikivoyage
    wv_terms = ["旅行", "旅游 指南", "城市 景点", "美食", "住宿", "交通", "文化 历史", "自然 风光", "欧洲 旅行", "亚洲 旅行"]
    wv = []
    for t in wv_terms:
        wv += list_titles("zh.wikivoyage.org", "search", t, 50)
    wv = list(dict.fromkeys(wv))
    plan.append(("zh.wikivoyage.org", "中文维基导游", "wikivoyage", wv[:180]))
    # Wikiversity
    xu_terms = ["课程 学习", "数学", "物理", "计算机", "经济学", "心理学", "语言学", "哲学", "教育 教学", "历史"]
    xu = []
    for t in xu_terms:
        xu += list_titles("zh.wikiversity.org", "search", t, 50)
    xu = list(dict.fromkeys(xu))
    plan.append(("zh.wikiversity.org", "中文维基学院", "wikiversity", xu[:120]))

    docs_path = OUT / "documents_wiki.jsonl"
    with open(docs_path, "a", encoding="utf-8") as df:
        for host, source_name, short, titles in plan:
            print("PLAN", host, len(titles), flush=True)
            for i in range(0, len(titles), 20):
                batch = titles[i:i + 20]
                try:
                    pages = fetch_batch(host, batch)
                except Exception as e:
                    print("batch err", e); continue
                for pg in pages:
                    if "missing" in pg or "extract" not in pg or not pg.get("extract"):
                        continue
                    rev = (pg.get("revisions") or [{}])[0]
                    revid = rev.get("revid")
                    if not revid:
                        continue
                    snap_file = SNAP / f"{short}_{revid}.json"
                    rec = {"doc_id": f"{short}_{revid}", "site": host, "source_name": source_name, "kind": short,
                           "title": pg.get("title"), "pageid": pg.get("pageid"), "revid": revid,
                           "rev_timestamp": rev.get("timestamp"), "url": f"https://{host}/wiki/" + str(pg.get("title", "")).replace(" ", "_"),
                           "permalink": f"https://{host}/w/index.php?oldid={revid}",
                           "license": {"wikipedia": "CC BY-SA 4.0", "wikinews": "CC BY 4.0", "wikibooks": "CC BY-SA 4.0", "wikivoyage": "CC BY-SA 4.0", "wikiversity": "CC BY-SA 4.0"}[short],
                           "license_url": "https://creativecommons.org/licenses/by/4.0/" if short == "wikinews" else "https://creativecommons.org/licenses/by-sa/4.0/",
                           "fetched_at": datetime.datetime.now().isoformat(timespec="seconds")}
                    if not snap_file.exists():
                        snap_file.write_text(json.dumps({"doc_id": rec["doc_id"], "title": rec["title"], "revid": revid, "extract": pg["extract"]}, ensure_ascii=False), encoding="utf-8")
                    rec["snapshot_path"] = str(snap_file.relative_to(RUN)).replace("\\", "/")
                    rec["snapshot_sha256"] = hashlib.sha256(snap_file.read_bytes()).hexdigest()
                    rec["extract_chars"] = len(pg["extract"])
                    df.write(json.dumps(rec, ensure_ascii=False) + "\n"); df.flush()
                print("batch", i, len(batch), flush=True)
    print("DONE docs:", sum(1 for _ in open(docs_path, encoding="utf-8")), "api calls:", _ops[0])


if __name__ == "__main__":
    main()
