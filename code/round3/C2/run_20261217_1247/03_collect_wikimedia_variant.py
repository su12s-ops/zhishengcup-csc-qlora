# -*- coding: utf-8 -*-
"""Re-fetch zh.wikinews / zh.wikiversity snapshots with MediaWiki variant=zh-cn (SSOT conversion)."""
import json, time, hashlib, datetime, requests
from pathlib import Path

RUN = Path(__file__).resolve().parent
OUT = RUN / "03_collection"; SNAP = OUT / "snapshots_wiki_zhcn"; SNAP.mkdir(exist_ok=True)
DOCS = OUT / "documents_wiki.jsonl"; LOG = OUT / "fetch_log_wikimedia.jsonl"
UA = "ZhishengbeiC2/1.0 (academic corpus pilot; local contact: c2-research@example.invalid)"
S = requests.Session(); S.headers.update({"User-Agent": UA})
last = [0.0]


def main():
    rows = [json.loads(x) for x in DOCS.read_text(encoding="utf-8").splitlines() if x.strip()]
    todo = [r for r in rows if r["kind"] in ("wikinews", "wikiversity")]
    have = {json.loads(x)["doc_id"] for x in DOCS.read_text(encoding="utf-8").splitlines() if x.strip() and "_zhcn" in x}
    todo = [r for r in todo if r["doc_id"] + "_zhcn" not in have]
    print("todo", len(todo), flush=True)
    with open(DOCS, "a", encoding="utf-8") as f:
        for r in todo:
            while time.time() - last[0] < 1.0: time.sleep(0.05)
            try:
                j = S.get(f"https://{r['site']}/w/api.php", params={"action": "parse", "oldid": str(r["revid"]), "prop": "text", "variant": "zh-cn", "format": "json", "formatversion": "2"}, timeout=60).json()
                last[0] = time.time()
                if "parse" not in j: continue
                h = j["parse"].get("text", "")
                if isinstance(h, dict): h = h.get("*", "")
                if not h: continue
                rec = dict(r); rec["doc_id"] = r["doc_id"] + "_zhcn"; rec["title"] = j["parse"].get("title", r["title"]); rec["variant"] = "zh-cn"
                sf = SNAP / f"{rec['doc_id']}.json"
                sf.write_text(json.dumps({"doc_id": rec["doc_id"], "title": rec["title"], "revid": r["revid"], "html": h}, ensure_ascii=False), encoding="utf-8")
                rec["snapshot_path"] = str(sf.relative_to(RUN)).replace("\\", "/")
                rec["snapshot_sha256"] = hashlib.sha256(sf.read_bytes()).hexdigest()
                rec["fetched_at"] = datetime.datetime.now().isoformat(timespec="seconds")
                rec["extract_chars"] = len(h)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            except Exception as e:
                print("err", e, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
