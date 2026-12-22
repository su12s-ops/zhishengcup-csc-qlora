# -*- coding: utf-8 -*-
"""C2 non-Wikimedia collection: docs.python.org, MDN zh-CN, WHO zh, gov.cn gongbao.

Stores HTML snapshots and documents_web.jsonl, fetch_log_web.jsonl.
"""
import json
import time
import hashlib
import datetime
import random
import re
import requests
from pathlib import Path
from lxml import html as LH
from urllib.parse import urljoin

RUN = Path(__file__).resolve().parent
OUT = RUN / "03_collection"
SNAP = OUT / "snapshots_web"
SNAP.mkdir(parents=True, exist_ok=True)
LOGF = OUT / "fetch_log_web.jsonl"
DOCS = OUT / "documents_web.jsonl"
UA = "Mozilla/5.0 (compatible; ZhishengbeiC2Research/1.0; local academic corpus pilot)"
S = requests.Session(); S.headers.update({"User-Agent": UA})
_last = [0.0]


def get(url, sleep=0.7, ok404=False):
    dt = time.time() - _last[0]
    if dt < sleep: time.sleep(sleep - dt)
    for attempt in range(3):
        try:
            r = S.get(url, timeout=45)
            _last[0] = time.time()
            with open(LOGF, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": datetime.datetime.now().isoformat(timespec="seconds"), "url": url, "status": r.status_code, "bytes": len(r.content)}, ensure_ascii=False) + "\n")
            if r.status_code == 200: return r
            if r.status_code in (404, 403) and ok404: return r
        except Exception as e:
            print("ERR", url[:100], str(e)[:80], flush=True)
        time.sleep(3 + attempt * 3)
    return None


def doc_write(rec):
    with open(DOCS, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def snapshot(short, html_bytes, title, url, extra=None):
    d = hashlib.sha256(html_bytes).hexdigest()[:16]
    p = SNAP / f"{short}_{d}.html"
    if not p.exists(): p.write_bytes(html_bytes)
    rec = {"doc_id": f"{short}_{d}", "kind": short, "title": title, "url": url,
           "fetched_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "snapshot_path": str(p.relative_to(RUN)).replace("\\", "/"),
           "snapshot_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
           "bytes": len(html_bytes)}
    if extra: rec.update(extra)
    return rec


def main():
    if DOCS.exists():
        print("documents_web exists; skip"); return

    # ---- docs.python.org/zh-cn ----
    r = get("https://docs.python.org/zh-cn/3/contents.html")
    t = r.content.decode("utf-8", "ignore")
    links = re.findall(r'href="([^"#]+\.html)"', t)
    links = [x for x in links if not x.startswith("http") and (x.startswith("tutorial/") or x.startswith("library/") or x.startswith("howto/") or x.startswith("faq/"))]
    links = list(dict.fromkeys(links))
    rnd = random.Random(20261217); rnd.shuffle(links)
    links = links[:110]
    print("python links", len(links), flush=True)
    n = 0
    for link in links:
        u = "https://docs.python.org/zh-cn/3/" + link
        rr = get(u)
        if not rr: continue
        rec = snapshot("python_docs", rr.content, link, u, {"license": "Python Software Foundation License Version 2", "site": "docs.python.org/zh-cn"})
        doc_write(rec); n += 1
        if n >= 120: break
    print("python docs", n, flush=True)

    # ---- MDN zh-CN ----
    r = get("https://developer.mozilla.org/zh-CN/docs/Web/JavaScript/Guide")
    t = r.content.decode("utf-8", "ignore")
    links = sorted(set(re.findall(r'href="(/zh-CN/docs/[^"#?]+)"', t)))
    rnd = random.Random(20261218); rnd.shuffle(links)
    links = links[:90]
    print("mdn links", len(links), flush=True)
    n = 0
    for link in links:
        u = "https://developer.mozilla.org" + link
        rr = get(u)
        if not rr or rr.status_code != 200: continue
        rec = snapshot("mdn", rr.content, link.split("/")[-1], u, {"license": "CC BY-SA 2.5+", "site": "developer.mozilla.org/zh-CN"})
        doc_write(rec); n += 1
    print("mdn", n, flush=True)

    # ---- WHO ----
    r = get("https://www.who.int/zh/news-room/fact-sheets")
    t = r.content.decode("utf-8", "ignore")
    links = sorted(set(re.findall(r'href="([^"]*fact-sheets/detail/[^"#?]+)"', t)))
    links = list(dict.fromkeys([x if x.startswith("http") else "https://www.who.int" + x for x in links]))
    rnd = random.Random(20261219); rnd.shuffle(links); links = links[:70]
    print("who links", len(links), flush=True)
    n = 0
    for u in links:
        rr = get(u)
        if not rr or rr.status_code != 200: continue
        rec = snapshot("who", rr.content, u.rsplit("/", 1)[-1], u, {"license": "CC BY-NC-SA 3.0 IGO", "site": "www.who.int/zh"})
        doc_write(rec); n += 1
    print("who", n, flush=True)

    # ---- gov.cn gongbao (fresh issue index) ----
    rg = get("https://www.gov.cn/gongbao/gbgl.json")
    j = json.loads(rg.content.decode("utf-8", "ignore"))
    vals = j[0]["values"]
    issue_urls = []
    for y in list(vals.keys())[:3]:
        for k, v in vals[y].items():
            issue_urls.append((y, k, v.get("gname")))
    print("gongbao issues", len(issue_urls), issue_urls[:3], flush=True)
    rnd = random.Random(20261220); rnd.shuffle(issue_urls)
    n = 0
    for y, k, u in issue_urls[:30]:
        rr = get(u)
        if not rr: continue
        tt = rr.content.decode("utf-8", "ignore")
        cl = list(dict.fromkeys(re.findall(r'href="([^"]*content_[0-9]+\.html?)"', tt)))
        cl = [urljoin(u, x) for x in cl]
        for cu in cl[:20]:
            rrr = get(cu)
            if not rrr or rrr.status_code != 200: continue
            rec = snapshot("gongbao", rrr.content, cu.rsplit("/", 1)[-1], cu, {"license": "著作权法第五条第一项", "site": "www.gov.cn/gongbao"})
            doc_write(rec); n += 1
        if n >= 140: break
    print("gongbao", n, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
