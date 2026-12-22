import requests, re, time, json
from urllib.parse import urljoin
from lxml import html

s = requests.Session()
base = "https://www.gov.cn/gongbao/"
catalog = s.get(base + "gbgl.json", timeout=20).json()[0]["values"]["2025年"]
items = []
for ix, entry in enumerate(catalog.values()):
    if ix % 3 == 2:
        continue
    url = entry["gname"]
    try:
        doc = html.fromstring(s.get(url, timeout=10).content.decode())
        for a in doc.xpath('//a[contains(@href,"content_")]'):
            title = re.sub(r"\s+", "", a.text_content())
            if re.search(
                "办法|条例|规定|细则|规则|规范|方案|意见|规划", title
            ) and not re.search(
                "修改|废止|目录|决定|批复|军事|军队|武器|公安|出口管制|中央军委|解读|习近平|…|国务院公报增刊",
                title,
            ):
                items.append([title, urljoin(url, a.get("href"))])
    except Exception as e:
        print(e)
    time.sleep(0.35)
json.dump(
    items, open("round2/logs/catalog.json", "w", encoding="utf8"), ensure_ascii=False
)
for i, (t, u) in enumerate(items):
    print(i, t.split("号）")[-1][:36])
