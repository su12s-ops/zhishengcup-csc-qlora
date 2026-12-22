# -*- coding: utf-8 -*-
"""Assign content domain and genre for the 1000 selected sentences (deterministic keyword rules)."""
import json, re, collections
from pathlib import Path

RUN = Path(__file__).resolve().parent
rows = [json.loads(x) for x in (RUN / "08_selected_with_split.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]

DOMAINS = ["政务", "新闻时事", "百科科普", "科技", "教育", "文学", "日常", "办公", "医疗", "财经", "历史文化", "社会评论"]

KW = [
 ("历史文化", r"历史|古代|王朝|世纪|战役|战争|文物|考古|遗址|皇帝|清朝|明朝|宋朝|唐朝|汉朝|民国|纪念馆|博物馆|传统|节日|书法|绘画|建筑"),
 ("文学", r"小说|诗人|诗歌|散文|作家|文学|戏剧|京剧|戏曲|电影|音乐|艺术|故事|童话|主人公"),
 ("财经", r"经济|金融|银行|货币|市场|股票|债券|投资|财政|贸易|税收|企业|经营|会计|审计|价格|成本|利润|工资|贷款"),
 ("办公", r"办公|会议|文件|行政|人力资源|项目管理|工作报告|公文|档案|表格|通知|岗位|职责|部门"),
 ("社会评论", r"社会|公众|舆论|评论|民生|公平|正义|道德|伦理|公益|志愿者|社区|居民"),
 ("科技", r"技术|计算机|软件|程序|网络|数据|算法|科学|物理|化学|生物|数学|工程|机器|系统|互联网|信息"),
 ("医疗", r"医疗|健康|疾病|医生|医院|药品|疫苗|患者|治疗|诊断|护理|营养|卫生|医保"),
 ("教育", r"学校|学生|教师|课程|教育|学习|教学|课堂|教材|考试|毕业|招生|教师|校园"),
 ("日常", r"生活|旅行|家庭|购物|饮食|住宿|交通|天气|旅游|景点|地铁|公交|商场|朋友|家人"),
 ("新闻时事", r"记者|新闻|报道|发布|政府|国家|会议|协会|活动|仪式|开幕|举行"),
]


def classify(r):
    k = r["kind"]; t = r["text"]; title = r.get("title") or ""
    s = t + " " + title
    if k == "gongbao": return "政务"
    if k == "wikinews": return "新闻时事"
    if k == "who": return "医疗"
    if k in ("python_docs", "mdn"): return "科技"
    if k == "wikivoyage": return "日常"
    if k in ("wikibooks", "wikiversity"): return "教育"
    for d, pat in KW:
        if re.search(pat, s): return d
    return "百科科普"


def genre(r):
    k = r["kind"]; t = r["text"]
    if k == "gongbao": return "公文"
    if k == "wikinews": return "报道"
    if k == "who": return "科普说明"
    if k in ("python_docs", "mdn"): return "技术说明"
    if k == "wikivoyage": return "说明"
    if k in ("wikibooks", "wikiversity"): return "教材说明"
    if re.search(r"认为|值得|应该|不能|应当|或许|值得思考|而言", t): return "议论"
    if re.search(r"年|时候|当时|后来|那时|曾经", t) and re.search(r"去世|出生|成为|开始|结束|到达|离开|写|创作", t): return "叙事"
    return "说明"


out = []
for r in rows:
    r["domain"] = classify(r); r["genre"] = genre(r); out.append(r)
(RUN / "10_classified.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
print(collections.Counter(r["domain"] for r in out))
print(collections.Counter(r["genre"] for r in out))
print(collections.Counter((r["kind"], r["domain"]) for r in out).most_common(30))
