# -*- coding: utf-8 -*-
"""C2.1 保护范围识别（修复版）——独立于生成器的候选保护信号。

修复要点（对应 C2_INDEPENDENT_AUDIT P1）：
  1. `_ensure_pos()` 返回 pseg 模块（C2 漏了 return，导致 pseg=None → AttributeError → 被 except pass 吞掉）。
  2. 不再静默降级：`detect(..., strict=True)` 在词性模块不可用/运行异常时抛 ProtectionUnavailable。
     调用方要保存 `last_diagnostic()` 的原因与受影响样本。
  3. POS 实体的所有出现都加入（C2 在 text.find 后 break，只保护第一次出现）。
  4. 同一实体前后缀/长名称嵌套：按最长名称做边界合并，并做「完整名称边界」扩展。
  5. 输出均为候选信号（source 标注），不是最终裁决；是否真专名由 07_protection_audit.py 逐条判。

API: detect(text, use_pos=True, strict=True) -> [{"start","end","text","source"}]
     last_diagnostic() -> dict
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = json.loads((HERE / "06_name_library.json").read_text(encoding="utf-8"))

REQUIRED = ["国家政务大数据平台", "国家企业信用信息公示系统", "全国信用信息共享平台", "全国职称评审信息查询系统"]

SUFFIX = r"(?:常务委员会|委员会|人民政府|人民法院|人民检察院|办公厅|办公室|管理局|监督管理局|管理委员会|研究院|科学院|工程院|大学|学院|医院|银行|交易所|检察院|公安局|税务局|海关|协会|学会|基金会|联合会|中心|公司|集团|出版社|电视台|广播电台|报社|平台|系统|平台有限责任公司)"
ORG_RE = re.compile(r"[\u4e00-\u9fff]{2,14}" + SUFFIX)
SYS_RE = re.compile(r"(?:国家|全国|中国|中央)[\u4e00-\u9fff]{1,14}(?:平台|系统)")
PLACE_RE = re.compile(r"[\u4e00-\u9fff]{2,6}(?:省|市|自治区|自治州|自治县|特别行政区|县|区|镇|村|乡|街道|大道|路|街|巷|广场|公园|山|江|河|湖|岛|海)")
UNIT_RE = re.compile(r"[0-9０-９]+(?:\.[0-9]+)?(?:%|％|公斤|千克|千米|公里|米|厘米|毫米|天|分钟|小时|年|月|日|人|元|吨|岁|次|个|条|项|份|点|家|种|级|名|度|倍|期|章|款|位|所|平方米|立方米)")

# 完整名称边界扩展：POS 实体后紧跟的量词/舰名/机构类后缀
BOUNDARY_SUFFIX = ["新闻频道", "广播电台", "电视台", "委员会", "人民政府", "学院", "大学", "医院", "公司", "集团",
                   "银行", "出版社", "研究所", "研究院", "中心", "协会", "学会", "基金会", "平台", "系统",
                   "号舰", "号", "级舰", "级", "型", "号船", "号潜艇", "号战列舰"]
BOUNDARY_SUFFIX = sorted(BOUNDARY_SUFFIX, key=len, reverse=True)

_POS = None
_POS_ERROR = None
_LAST = {"called": False, "use_pos": None, "pos_ok": None, "error": None, "n_spans": 0}


class ProtectionUnavailable(RuntimeError):
    pass


def _ensure_pos():
    """Return jieba.posseg module; raises ProtectionUnavailable on any failure.

    FIX: C2 版最后没有 `return _POS`，返回 None 后 AttributeError 被 except pass 吞掉。
    """
    global _POS, _POS_ERROR
    if _POS is not None:
        return _POS
    try:
        import jieba.posseg as pseg  # noqa: F401
        # 最小冒烟：确保 cut 真能跑
        list(pseg.cut("测试"))
        _POS = pseg
        return _POS
    except BaseException as e:  # noqa: BLE001 - 需要记录任何失败原因
        _POS_ERROR = "%s: %s" % (type(e).__name__, e)
        raise ProtectionUnavailable(_POS_ERROR)


def pos_status():
    try:
        _ensure_pos()
        return {"ok": True, "error": None}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}


def last_diagnostic():
    return dict(_LAST)


def _add_all(text, word, src, add):
    """C2 FIX: 所有出现都加（C2 用 text.find 找到一次就 break，只保护第一处）。"""
    i = text.find(word)
    while i >= 0:
        add(i, i + len(word), src)
        i = text.find(word, i + 1)


def _extend_boundary(text, a, b):
    """把 `a:b` 的实体向右扩到完整名称边界（只吞白名单后缀，不吞普通字）。"""
    rest = text[b:]
    for suf in BOUNDARY_SUFFIX:
        if rest.startswith(suf) and len(suf) > 0:
            # 已含在 span 内则不动
            return b + len(suf)
    return b


def detect(text: str, use_pos: bool = True, strict: bool = True):
    """Return candidate protected spans [{start,end,text,source}] (merged).

    strict=True (default): 词性模块不可用时抛 ProtectionUnavailable（不再静默跳过）。
    strict=False: 记录到 last_diagnostic()，返回无 POS 的结果（调用方必须检查 pos_ok）。
    """
    global _LAST
    raw = []

    def add(a, b, src):
        if 0 <= a < b <= len(text):
            raw.append((a, b, src))

    # 1) name library, all occurrences (already loops all)
    for nm in LIB["names"]:
        _add_all(text, nm, "name_library", add)
    # 2) regex boundary rules
    for m in ORG_RE.finditer(text): add(m.start(), m.end(), "org_suffix")
    for m in SYS_RE.finditer(text): add(m.start(), m.end(), "system_pattern")
    for m in PLACE_RE.finditer(text): add(m.start(), m.end(), "place_pattern")
    for m in UNIT_RE.finditer(text): add(m.start(), m.end(), "unit")

    pos_ok = None
    err = None
    if use_pos and text:
        try:
            pseg = _ensure_pos()
            pos_ok = True
            for w in pseg.cut(text):
                if w.flag and (w.flag.startswith("nr") or w.flag.startswith("ns") or w.flag.startswith("nt") or w.flag == "nz"):
                    i = text.find(w.word)
                    while i >= 0:
                        b = _extend_boundary(text, i, i + len(w.word))
                        add(i, b, "pos_" + w.flag)
                        i = text.find(w.word, i + 1)
        except ProtectionUnavailable as e:
            pos_ok = False
            err = str(e)
            _LAST = {"called": True, "use_pos": use_pos, "pos_ok": False, "error": err, "n_spans": 0}
            if strict:
                raise
            # strict=False: caller must check pos_ok; do not pretend the check ran
        except Exception as e:  # noqa: BLE001
            pos_ok = False
            err = "%s: %s" % (type(e).__name__, e)
            _LAST = {"called": True, "use_pos": use_pos, "pos_ok": False, "error": err, "n_spans": 0}
            if strict:
                raise ProtectionUnavailable(err)
    elif use_pos and not text:
        pos_ok = True

    raw.sort()
    merged = []
    for a, b, s in raw:
        if merged and a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
                merged[-1][2] += "|" + s
        else:
            merged.append([a, b, s])
    out = [{"start": a, "end": b, "text": text[a:b], "source": s} for a, b, s in merged]
    _LAST = {"called": True, "use_pos": use_pos,
             "pos_ok": (pos_ok if use_pos else None), "error": err, "n_spans": len(out)}
    return out


def overlaps(span, protects):
    a, b = span
    return any(p["start"] < b and a < p["end"] for p in protects)


def assert_required():
    for nm in REQUIRED:
        ds = detect("这是" + nm + "的说明。", use_pos=False)
        # merged span may start earlier (org regex); must fully cover the required name
        if not any(d["start"] <= 2 and d["end"] >= 2 + len(nm) for d in ds):
            raise AssertionError("protect miss " + nm)
    return len(REQUIRED)


if __name__ == "__main__":
    print(json.dumps(detect("国家政务大数据平台和国家企业信用信息公示系统、全国信用信息共享平台、全国职称评审信息查询系统都在运行。"), ensure_ascii=False))
    print(assert_required())
    print(json.dumps(last_diagnostic(), ensure_ascii=False))
