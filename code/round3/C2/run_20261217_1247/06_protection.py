# -*- coding: utf-8 -*-
"""C2 保护范围识别（独立于生成器）：完整名称库 + 边界规则 + jieba 词性实体。

要求：生成前保护人名、地名、机构、平台、系统、项目和计划的完整名称。
审核器必须自行从正确句重识别保护范围；不能只保护名称前缀。
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = json.loads((HERE / "06_name_library.json").read_text(encoding="utf-8"))

# 必需四个回归名称（原文来自任务要求）
REQUIRED = ["国家政务大数据平台", "国家企业信用信息公示系统", "全国信用信息共享平台", "全国职称评审信息查询系统"]

# 常见机构/平台/系统后缀；匹配取最长边界
SUFFIX = r"(?:常务委员会|委员会|人民政府|人民法院|人民检察院|办公厅|办公室|管理局|监督管理局|管理委员会|研究院|科学院|工程院|大学|学院|医院|银行|交易所|人民法院|检察院|公安局|税务局|海关|协会|学会|基金会|联合会|中心|公司|集团|出版社|电视台|广播电台|报社|平台|系统|平台有限责任公司)"
ORG_RE = re.compile(r"[\u4e00-\u9fff]{2,14}" + SUFFIX)
SYS_RE = re.compile(r"(?:国家|全国|中国|中央)[\u4e00-\u9fff]{1,14}(?:平台|系统)")
# 地名：省/市/县/区/镇/村/山/江/河/湖等单一常见后缀，保守匹配 2~8 字并排除常用词
PLACE_RE = re.compile(r"[\u4e00-\u9fff]{2,6}(?:省|市|自治区|自治州|自治县|特别行政区|县|区|镇|村|乡|街道|大道|路|街|巷|广场|公园|山|江|河|湖|岛|海)")
# 数字+单位（本轮文本过滤不含数字；审核仍重算）
UNIT_RE = re.compile(r"[0-9０-９]+(?:\.[0-9]+)?(?:%|％|公斤|千克|千米|公里|米|厘米|毫米|天|分钟|小时|年|月|日|人|元|吨|岁|次|个|条|项|份|点|家|种|级|名|度|倍|期|章|款|位|所|平方米|立方米)")

_POS = None


def _ensure_pos():
    global _POS
    if _POS is None:
        import sys
        p = HERE / "05_generators_pkgs"
        # C1 packages path (jieba etc.) is normally on sys.path via caller
        import jieba.posseg as pseg
        _POS = pseg


def detect(text: str, use_pos: bool = True):
    """Return list of protected spans [{start,end,text,source}] (merged)."""
    raw = []

    def add(a, b, src):
        if 0 <= a < b <= len(text):
            raw.append((a, b, src))

    # 1) independent name library: longest names first, allow overlap-free
    for nm in LIB["names"]:
        st = 0
        while True:
            i = text.find(nm, st)
            if i < 0: break
            add(i, i + len(nm), "name_library")
            st = i + 1
    # 2) regex boundary rules
    for m in ORG_RE.finditer(text): add(m.start(), m.end(), "org_suffix")
    for m in SYS_RE.finditer(text): add(m.start(), m.end(), "system_pattern")
    for m in PLACE_RE.finditer(text):
        # avoid over-greedy "城市/地方" etc false positives by requiring >=2 chars before suffix
        add(m.start(), m.end(), "place_pattern")
    for m in UNIT_RE.finditer(text): add(m.start(), m.end(), "unit")
    # 3) jieba POS entities (nr 人名 / ns 地名 / nt 机构 / nz 专名)
    if use_pos and text:
        try:
            pseg = _ensure_pos()
            for w in pseg.cut(text):
                if w.flag and (w.flag.startswith("nr") or w.flag.startswith("ns") or w.flag.startswith("nt") or w.flag == "nz"):
                    i = text.find(w.word)
                    ok = False
                    while i >= 0:
                        if text[i:i + len(w.word)] == w.word: ok = True; add(i, i + len(w.word), "pos_" + w.flag); break
                        i = text.find(w.word, i + 1)
        except Exception:
            pass
    # merge overlapping intervals
    raw.sort()
    merged = []
    for a, b, s in raw:
        if merged and a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
                merged[-1][2] += "|" + s
        else:
            merged.append([a, b, s])
    return [{"start": a, "end": b, "text": text[a:b], "source": s} for a, b, s in merged]


def overlaps(span, protects):
    a, b = span
    return any(p["start"] < b and a < p["end"] for p in protects)


def assert_required():
    for nm in REQUIRED:
        ds = detect("这是" + nm + "的说明。", use_pos=False)
        if not any(d["start"] == 2 and d["end"] == 2 + len(nm) for d in ds):
            raise AssertionError("protect miss " + nm)
    return len(REQUIRED)


if __name__ == "__main__":
    print(json.dumps(detect("国家政务大数据平台和国家企业信用信息公示系统、全国信用信息共享平台、全国职称评审信息查询系统都在运行。"), ensure_ascii=False))
    print(assert_required())
