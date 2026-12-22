# -*- coding: utf-8 -*-
"""Write C2 sources.csv, licence evidence and source probe log."""
import csv
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent
OUT = RUN / "02_sources"
OUT.mkdir(exist_ok=True)

# -------- source registry (what this round actually attempted) --------
sources = [
    dict(source_id="wikinews", domain="新闻时事", genre="报道", publisher="中文维基新闻贡献者（Wikimedia）", site="zh.wikinews.org",
         main="中文维基新闻", backup="维基百科新闻动态/其他开放新闻源", entry="https://zh.wikinews.org/w/api.php（allpages → prop=extracts，固定 oldid 快照）",
         method="MediaWiki API 批量取 extract(explaintext)，保存 oldid/permalink/sha256", est="18686 篇（站点统计 articles，2026-12-17）",
         terms="CC BY 4.0 · 署名 · 允许改编（须注明来源与许可）", fallback="改用维基百科、维基学院等开放文本；不足则按比例缩小试验，不用另一类公文补缺", used="是", count_target=140),
    dict(source_id="wikipedia", domain="百科科普", genre="说明", publisher="中文维基百科贡献者（Wikimedia）", site="zh.wikipedia.org",
         main="中文维基百科", backup="中文维基学院/维基教科书", entry="https://zh.wikipedia.org/w/api.php（Category:典范条目 → prop=extracts）",
         method="MediaWiki API 批量取 extract(explaintext)，固定 oldid", est="约 200 万条目（典范条目≥500）", terms="CC BY-SA 4.0 · 署名-相同方式共享", fallback="减少配额并将未满额如实披露", used="是", count_target=150),
    dict(source_id="wikibooks", domain="教育", genre="教材/说明", publisher="中文维基教科书贡献者（Wikimedia）", site="zh.wikibooks.org",
         main="中文维基教科书", backup="中文维基学院", entry="https://zh.wikibooks.org/w/api.php（search 关键词 + prop=extracts）",
         method="MediaWiki API 取固定 oldid extract", est="3883 篇（站点统计）", terms="CC BY-SA 4.0 · 署名-相同方式共享", fallback="维基学院", used="是", count_target=100),
    dict(source_id="wikivoyage", domain="日常旅行", genre="说明", publisher="中文维基导游贡献者（Wikimedia）", site="zh.wikivoyage.org",
         main="中文维基导游", backup="维基百科旅行条目", entry="https://zh.wikivoyage.org/w/api.php（search 关键词 + prop=extracts）",
         method="MediaWiki API 取固定 oldid extract", est="5598 篇（站点统计）", terms="CC BY-SA 4.0 · 署名-相同方式共享", fallback="缩小该文体目标", used="是", count_target=90),
    dict(source_id="wikiversity", domain="教育", genre="讲义/说明", publisher="中文维基学院贡献者（Wikimedia）", site="zh.wikiversity.org",
         main="中文维基学院", backup="中文维基教科书", entry="https://zh.wikiversity.org/w/api.php（search 关键词 + prop=extracts）",
         method="MediaWiki API 取固定 oldid extract", est="7004 篇（站点统计，含大量子页面）", terms="CC BY-SA 4.0 · 署名-相同方式共享", fallback="缩小该文体目标", used="是", count_target=50),
    dict(source_id="python_docs", domain="科技", genre="说明/技术讲解", publisher="Python 软件基金会（Python 文档中文翻译贡献者）", site="docs.python.org/zh-cn/",
         main="Python 官方中文文档", backup="MDN 中文文档", entry="https://docs.python.org/zh-cn/3/（contents.html 的章节页）",
         method="HTML 正文段落抽取（div.body p），过滤代码", est="数百页说明文本", terms="Python Software Foundation License Version 2；文档示例/代码另为 0BSD", fallback="MDN 中文", used="是", count_target=130),
    dict(source_id="mdn", domain="科技", genre="说明/技术讲解", publisher="Mozilla 贡献者（MDN Web 文档）", site="developer.mozilla.org/zh-CN/",
         main="MDN 中文文档", backup="Python 中文文档", entry="https://developer.mozilla.org/zh-CN/docs/（Web 开发入门章节）",
         method="HTML 正文段落抽取，过滤代码", est="大量中文条目", terms="CC BY-SA 2.5 及以上 · 署名-相同方式共享", fallback="Python 中文文档", used="是", count_target=130),
    dict(source_id="who", domain="医疗健康", genre="科普说明", publisher="世界卫生组织（WHO）", site="www.who.int/zh/",
         main="WHO 中文事实清单/健康专题", backup="维基百科医疗条目", entry="https://www.who.int/zh/news-room/fact-sheets（专题列表页）",
         method="HTML 正文段落抽取，只取专题正文", est="百余篇事实清单", terms="CC BY-NC-SA 3.0 IGO · 署名-非商业-相同方式共享（仅非商业）", fallback="删掉 WHO 配额，用维基百科医疗条目补披露", used="是", count_target=90),
    dict(source_id="gongbao", domain="政务", genre="公文", publisher="国务院各部门/国务院办公厅（国务院公报）", site="www.gov.cn/gongbao/",
         main="国务院公报", backup="中国政府网政策文件", entry="https://www.gov.cn/gongbao/（当期目录→正文页）",
         method="HTML 正文 UCAP-CONTENT 段落抽取", est="2021–2026 六年数千篇", terms="著作权法第五条第一项（国家机关行政性质文件正文）", fallback="不扩量；按≤15%控制", used="是", count_target=120),
]

# other attempted, rejected sources (documented in source_probes)
probes = [
    dict(source_id="news_un", name="联合国新闻中文", url="https://news.un.org/zh/", status=200,
         licence="联合国网站版权声明：非经书面许可不得使用；另称“欢迎使用、转载新闻资料，请注明引自联合国网站”",
         result="许可表述不一致、范围不明，不纳入候选发布集", evidence="https://www.un.org/zh/about-us/copyright"),
    dict(source_id="people_cn", name="人民网", url="http://www.people.com.cn/", status=200,
         licence="版权声明：未经书面授权不得转载/使用", result="不满足开放许可，不纳入", evidence="人民网版权声明页"),
    dict(source_id="xinhuanet", name="新华网", url="http://www.xinhuanet.com/", status=200,
         licence="版权声明：未经授权不得转载、摘编", result="不满足开放许可，不纳入", evidence="http://www.xinhuanet.com//company/copyright.htm"),
    dict(source_id="kepu", name="中国科普博览", url="http://www.kepu.net.cn/", status=200,
         licence="版权声明：中国科学院计算机网络信息中心专属所有", result="不满足开放许可，不纳入", evidence="http://www.kepu.net.cn/about/bqsm/"),
    dict(source_id="wikisource", name="中文维基文库", url="https://zh.wikisource.org/", status=200,
         licence="CC BY-SA 4.0（siteinfo）", result="许可可用，但其文本以古籍/译文为主，难满足“当代标准汉语” → 本轮未纳入发布集", evidence="siteinfo rightsinfo"),
    dict(source_id="wikinews_old_probe", name="中文维基新闻旧入口", url="https://zh.wikinews.org/wiki/首页", status=200,
         licence="CC BY 4.0（siteinfo）", result="本轮用 API 成功；网页版首页可访问", evidence="siteinfo"),
    dict(source_id="gutenberg", name="Project Gutenberg 中文", url="https://www.gutenberg.org/browse/languages/zh", status=0,
         licence="public domain (US) 但多为古籍小说", result="非当代标准汉语，不纳入（C1 曾探测；C2 未作为候选）", evidence=""),
    dict(source_id="gov_gongbao_alt", name="中国政府网政策文件库（非公报）", url="https://www.gov.cn/zhengce/", status=0,
         licence="著作权法第五条第一项同类行政文件", result="与国务院公报同属政府出版体系，未扩用以免同一体系占比更高", evidence=""),
]

# licence evidence with retrieved quotes
lic = {
    "wikinews": {"license": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/", "evidence_url": "https://zh.wikinews.org/w/api.php?action=query&meta=siteinfo&siprop=general|rightsinfo", "quote": "'url': 'https://creativecommons.org/licenses/by/4.0/', 'text': 'Creative Commons Attribution 4.0'", "attribution": "中文维基新闻贡献者 + 来源 URL + 许可链接", "share_alike": False, "commercial_allowed": True, "modification_allowed": True},
    "wikipedia": {"license": "CC BY-SA 4.0", "url": "https://creativecommons.org/licenses/by-sa/4.0/deed.zh", "evidence_url": "https://zh.wikipedia.org/w/api.php?action=query&meta=siteinfo&siprop=general|rightsinfo", "quote": "'url': 'https://creativecommons.org/licenses/by-sa/4.0/deed.zh', 'text': 'Creative Commons Attribution-Share Alike 4.0'", "attribution": "中文维基百科贡献者 + 页面 oldid 永久链接 + 许可链接", "share_alike": True, "commercial_allowed": True, "modification_allowed": True},
    "wikibooks": {"license": "CC BY-SA 4.0", "url": "https://creativecommons.org/licenses/by-sa/4.0/deed.zh", "evidence_url": "https://zh.wikibooks.org/w/api.php?action=query&meta=siteinfo&siprop=general|rightsinfo", "quote": "Creative Commons Attribution-Share Alike 4.0", "attribution": "中文维基教科书贡献者", "share_alike": True, "commercial_allowed": True, "modification_allowed": True},
    "wikivoyage": {"license": "CC BY-SA 4.0", "url": "https://creativecommons.org/licenses/by-sa/4.0/deed.zh", "evidence_url": "https://zh.wikivoyage.org/w/api.php?action=query&meta=siteinfo&siprop=general|rightsinfo", "quote": "Creative Commons Attribution-Share Alike 4.0", "attribution": "中文维基导游贡献者", "share_alike": True, "commercial_allowed": True, "modification_allowed": True},
    "wikiversity": {"license": "CC BY-SA 4.0", "url": "https://creativecommons.org/licenses/by-sa/4.0/deed.zh", "evidence_url": "https://zh.wikiversity.org/w/api.php?action=query&meta=siteinfo&siprop=general|rightsinfo", "quote": "Creative Commons Attribution-Share Alike 4.0", "attribution": "中文维基学院贡献者", "share_alike": True, "commercial_allowed": True, "modification_allowed": True},
    "python_docs": {"license": "Python Software Foundation License Version 2", "url": "https://docs.python.org/zh-cn/3/license.html", "evidence_url": "https://docs.python.org/zh-cn/3/about.html", "quote": "本页面采用 Python 软件基金会许可证第 2 版授权。", "attribution": "Python 文档贡献者（docs.python.org/zh-cn）", "share_alike": False, "commercial_allowed": True, "modification_allowed": True},
    "mdn": {"license": "CC BY-SA 2.5+", "url": "https://creativecommons.org/licenses/by-sa/2.5/", "evidence_url": "https://developer.mozilla.org/zh-CN/docs/MDN/Writing_guidelines/Attrib_copyright_license", "quote": "知识共享 署名—相同方式共享（CC-BY-SA）V2.5 及以上版本发布", "attribution": "Mozilla 贡献者 + MDN URL", "share_alike": True, "commercial_allowed": True, "modification_allowed": True},
    "who": {"license": "CC BY-NC-SA 3.0 IGO", "url": "https://creativecommons.org/licenses/by-nc-sa/3.0/igo/deed.zh", "evidence_url": "https://www.who.int/zh/about/policies/publishing/copyright", "quote": "根据知识共享署名——非商业性使用——相同方式共享3.0政府间组织（CC BY-NC-SA 3.0 IGO）许可协议发布的世卫组织材料", "attribution": "世界卫生组织（WHO）", "share_alike": True, "commercial_allowed": False, "modification_allowed": True},
    "gongbao": {"license": "中华人民共和国著作权法第五条第一项", "url": "https://www.gov.cn/zhengce/2020-11/11/content_5561681.htm", "evidence_url": "https://www.gov.cn/gongbao/", "quote": "本法不适用于：（一）法律、法规，国家机关的决议、决定、命令和其他具有立法、行政、司法性质的文件，及其官方正式译文", "attribution": "国务院公报（www.gov.cn/gongbao）原文 URL", "share_alike": False, "commercial_allowed": True, "modification_allowed": True},
}
(OUT / "licence_evidence.json").write_text(json.dumps(lic, ensure_ascii=False, indent=2), encoding="utf-8")

with open(OUT / "sources.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["source_id", "内容领域", "文体", "原始发布方", "获取网站", "主渠道", "备选渠道", "具体入口", "获取方式", "预计可用量", "使用条件", "失败后的替代方案", "本次是否纳入", "目标条数"])
    for s in sources:
        w.writerow([s["source_id"], s["domain"], s["genre"], s["publisher"], s["site"], s["main"], s["backup"], s["entry"], s["method"], s["est"], s["terms"], s["fallback"], s["used"], s["count_target"]])

with open(OUT / "source_probes.jsonl", "w", encoding="utf-8") as f:
    for p in probes:
        f.write(json.dumps({"probe_date": "2026-12-17", **p}, ensure_ascii=False) + "\n")
print("wrote sources.csv, licence_evidence.json, source_probes.jsonl")
