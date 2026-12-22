"""Optional provenance refresh, prints drift instead of silently replacing an existing snapshot."""

from pathlib import Path
from hashlib import sha256
import requests, json, re, time
from lxml import html

R = Path(__file__).resolve().parent
s = requests.Session()


def parse(buf):
    doc = html.fromstring(buf.decode("utf8"))
    out = []
    for n, p in enumerate(doc.xpath('//*[@id="UCAP-CONTENT"]//p'), 1):
        t = "".join(p.text_content().split())
        t = re.sub("^第[一二三四五六七八九十百零]+条", "", t)
        if re.fullmatch("[一-龥，、]{25,79}。", t) and not re.search(
            "本[办法条规细章]|前[款项]|下列|自公布|年月日|之日起|中华人民共和国|习近平|国家秘密|依照|违反|前述|以上的|按照.*第|处罚|本级|另有|情形之一|^(其中|但是|对其|其他|上述|同时|其|并|或者|此外|具体|此|各地|为此|按照规定|属于|除|已经|有条件的)|[零一二三四五六七八九十百千万]+[年月日个次条款项级]|[军枪弹毒爆]|国务院令|县级以上|省级以上|相关规定执行|本行政区域|本单位|本部门|本机构",
            t,
        ):
            out.append(dict(p=n, text=t))
    return out


def fetch():
    for d in json.loads((R / "raw/catalog.json").read_text("utf8")):
        path = R / "raw" / (d["source_id"] + ".json")
        try:
            res = s.get(d["url"], timeout=15)
            res.raise_for_status()
            result = dict(
                **d,
                html_sha256=sha256(res.content).hexdigest(),
                paragraphs=parse(res.content),
            )
            if path.exists():
                old = json.loads(path.read_text("utf8"))
                assert old["paragraphs"] == result["paragraphs"], path
            else:
                path.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                    "utf8",
                    newline="\n",
                )
            print(path, len(result["paragraphs"]), flush=True)
        finally:
            time.sleep(0.45)


if __name__ == "__main__":
    fetch()
