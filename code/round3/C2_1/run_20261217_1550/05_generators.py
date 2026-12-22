# -*- coding: utf-8 -*-
"""C2 六类错误生成器（核心库）。

六类主机制（每次替换唯一主类型，重叠特征记 auxiliary）：
  homophone 同音字       near 近音与谐音      shape 形近字
  ime 拼音输入法误选      word 词语混淆与搭配    initial 首字母相同

所有候选先产生，再由 accept_candidate() 独立检查：边界/保护区/新词歧义/字频/上下文。
"""
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "05_generators_data"

_PKG = str(HERE.parents[1] / "C" / "packages")
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)
import jieba
from pypinyin import lazy_pinyin, Style, pinyin
from pypinyin.phrases_dict import phrases_dict as _PHRASES
from pypinyin.contrib.tone_convert import to_tone3 as _to_tone3

jieba.initialize()


def context_readings(text):
    """上下文读音：CHAR_READINGS 主读音 + pypinyin phrases_dict 最长短语覆盖（TONE3 数字调）。

    不使用 pypinyin 的文本级转换器（本机该版本在大量文本调用时出现堆损坏崩溃），
    改用其随包词典数据做最长匹配，并记录 evidence.reading。
    """
    out = [CHAR_READINGS.get(ch, "") for ch in text]
    i = 0
    n = len(text)
    while i < n:
        matched = False
        for L in range(min(8, n - i), 1, -1):
            w = text[i:i + L]
            ph = _PHRASES.get(w)
            if ph and len(ph) == L:
                try:
                    for k in range(L):
                        out[i + k] = _to_tone3(ph[k][0])
                except Exception:
                    pass
                i += L; matched = True; break
        if not matched: i += 1
    return out

# ------------------- lexical resources -------------------
FREQ = jieba.dt.FREQ
CHAR_FREQ = {w: c for w, c in FREQ.items() if len(w) == 1 and "\u4e00" <= w <= "\u9fff"}
CJK = re.compile(r"^[\u4e00-\u9fff]+$")

STOP = set("的了是在有和就不我你他她它们这那也就都而及与或一个上中下为以于之其被把让对从到说时年着过还又很更最可以可能应该需要等能将并")


def _load_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


# pinyin reading per char: use the primary (common) reading for candidate pools.
# Context-sensitive reading for the ORIGINAL char comes from lazy_pinyin(text) later.
# Precomputed to char_readings.json (pypinyin 0.55) to avoid 9.8k pypinyin calls at every import.
_cr_file = DATA / "char_readings.json"
if _cr_file.exists():
    CHAR_READINGS = json.loads(_cr_file.read_text(encoding="utf-8"))
else:
    CHAR_READINGS = {}
    for ch, fq in CHAR_FREQ.items():
        if fq >= 5:
            try:
                CHAR_READINGS[ch] = lazy_pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True)[0]
            except Exception:
                pass

# homophone groups: reading -> chars sorted by freq desc
_HOMO = defaultdict(list)
for ch, r in CHAR_READINGS.items():
    _HOMO[r].append(ch)
for r in _HOMO:
    _HOMO[r] = sorted(set(_HOMO[r]), key=lambda c: -CHAR_FREQ.get(c, 0))

# initial letter -> chars whose syllable starts with that letter, syllable differs
_INITIAL_CHAR = defaultdict(list)
_INITIAL_LETTER = {}
_BASE_PY = {}
for ch, r in CHAR_READINGS.items():
    base = r[:-1] if r and r[-1].isdigit() else r
    _BASE_PY[ch] = base
    _INITIAL_LETTER[ch] = base[:1] if base else ""
    if base:
        _INITIAL_CHAR[base[0]].append(ch)


def _variants(syllable: str):
    """Return list of (variant, confusion_group) for a toned TONE3 syllable."""
    if syllable and syllable[-1].isdigit():
        body, tone = syllable[:-1], syllable[-1]
    else:
        body, tone = syllable, ""
    out = []
    pairs_initial = [("zh", "z"), ("z", "zh"), ("ch", "c"), ("c", "ch"), ("sh", "s"), ("s", "sh"),
                     ("n", "l"), ("l", "n"), ("f", "h"), ("h", "f"), ("r", "l"), ("l", "r")]
    for a, b in pairs_initial:
        if body.startswith(a):
            out.append((b + body[len(a):] + tone, f"{a}/{b}"))
    finals = [("ing", "in"), ("in", "ing"), ("eng", "en"), ("en", "eng"), ("ang", "an"), ("an", "ang"),
              ("iang", "ian"), ("ian", "iang"), ("uang", "uan"), ("uan", "uang"), ("ong", "on"),
              ("iong", "ion")]
    for a, b in finals:
        if body.endswith(a):
            out.append((body[:-len(a)] + b + tone, f"{a}/{b}"))
    # drop same and duplicates
    seen = set(); res = []
    for v, g in out:
        if v != syllable and (v, g) not in seen:
            seen.add((v, g)); res.append((v, g))
    return res


_NEAR = defaultdict(list)  # reading -> [(char, group)]
for ch, r in CHAR_READINGS.items():
    for v, g in _variants(r):
        _NEAR[(v, g)].append(ch)

# shape pairs from data file
_shape_rows = _load_jsonl(DATA / "shape_pairs.jsonl")
SHAPE = defaultdict(list)  # correct -> [(wrong, note)]
for r in _shape_rows:
    SHAPE[r["correct"]].append((r["wrong"], r.get("note", "")))

# confusion pairs
_conf = _load_jsonl(DATA / "confusion_pairs.jsonl")
CONFUSION = []
for i, r in enumerate(_conf):
    CONFUSION.append(dict(r, idx=i))

# IME index: pinyin sequence (toneless, no separator) -> list of words
WORDS = {}
for w, c in FREQ.items():
    if 2 <= len(w) <= 4 and CJK.match(w) and c >= 10:
        WORDS[w] = c
_IME = defaultdict(list)
_INITIAL_WORD = defaultdict(list)
_WORD_PY = {}
_WORD_INIT = {}
for w, c in WORDS.items():
    try:
        sylls = [_BASE_PY.get(ch, "") for ch in w]
        ph = _PHRASES.get(w)
        if ph and len(ph) == len(w):
            try: sylls = [_to_tone3(x[0])[:-1] for x in ph]
            except Exception: pass
        if any(not s for s in sylls): continue
        key = "".join(sylls)
        _WORD_PY[w] = key
        _WORD_INIT[w] = "".join(s[0] for s in sylls)
        _IME[key].append(w)
        _INITIAL_WORD[_WORD_INIT[w]].append(w)
    except Exception:
        pass
for k in list(_IME):
    _IME[k] = sorted(set(_IME[k]), key=lambda w: -WORDS.get(w, 0))[:15]
for k in list(_INITIAL_WORD):
    _INITIAL_WORD[k] = sorted(set(_INITIAL_WORD[k]), key=lambda w: -WORDS.get(w, 0))[:20]

WORDS_BY_INIT = {k: v for k, v in _INITIAL_WORD.items() if len(v) > 1}


def sha(s):
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def _cand(t, start, end, correct, wrong, evidence, aux=None):
    return {"type": t, "start": start, "end": end, "correct": correct, "wrong": wrong,
            "rule_id": sha(t + "|" + correct + ">" + wrong), "evidence": evidence,
            "aux": aux or []}


# ------------------- six generators (candidate producers) -------------------

def gen_homophone(text):
    out = []
    rr = context_readings(text)
    if len(rr) != len(text):
        return out
    for i, ch in enumerate(text):
        if ch in STOP or CHAR_FREQ.get(ch, 0) < 100:
            continue
        r = rr[i]
        cands = [x for x in _HOMO.get(r, []) if x != ch][:12]
        for w in cands:
            if CHAR_FREQ.get(w, 0) < 20: continue
            out.append(_cand("homophone", i, i + 1, ch, w,
                             {"reading": r, "candidate_reading": r, "candidate_count": len(cands),
                              "char_freq": CHAR_FREQ.get(ch, 0), "candidate_freq": CHAR_FREQ.get(w, 0)},
                             aux=["same_initial"] if r[:1] and w and _initial_letter(w) == _initial_letter(ch) else []))
    return out


def _initial_letter(ch):
    return _INITIAL_LETTER.get(ch, "")


def _base_py(ch):
    return _BASE_PY.get(ch, "")


def gen_near(text):
    out = []
    rr = context_readings(text)
    if len(rr) != len(text): return out
    for i, ch in enumerate(text):
        if ch in STOP or CHAR_FREQ.get(ch, 0) < 100: continue
        r = rr[i]
        for v, g in _variants(r):
            # candidates whose primary reading is exactly v (same tone) — v != r
            for w in _HOMO.get(v, [])[:12]:
                if w == ch or CHAR_FREQ.get(w, 0) < 20: continue
                out.append(_cand("near", i, i + 1, ch, w,
                                 {"reading": r, "candidate_reading": v, "confusion": g,
                                  "candidate_count": len(_HOMO.get(v, []))}))
    return out


def gen_shape(text):
    out = []
    for i, ch in enumerate(text):
        for w, note in SHAPE.get(ch, []):
            if w == ch: continue
            out.append(_cand("shape", i, i + 1, ch, w, {"shape_note": note}))
    return out


def gen_ime(text):
    out = []
    toks = list(jieba.tokenize(text))
    for w, s, e in toks:
        if w not in WORDS or len(w) < 2: continue
        try:
            key = _WORD_PY.get(w)
            if not key: continue
        except Exception:
            continue
        group = _IME.get(key, [])
        if len(group) < 2: continue
        for cand in group[:12]:
            if cand == w: continue
            out.append(_cand("ime", s, e, w, cand,
                             {"pinyin": key, "candidate_count": len(group),
                              "word_freq": WORDS.get(w, 0), "candidate_freq": WORDS.get(cand, 0)}))
    return out


def gen_word(text):
    out = []
    for r in CONFUSION:
        a, b = r["correct"], r["wrong"]
        st = 0
        while True:
            i = text.find(a, st)
            if i < 0: break
            if "accept" not in r or re.search(r["accept"], text[max(0, i - 4):i + len(a) + 6]):
                out.append(_cand("word", i, i + len(a), a, b,
                                 {"confusion": r.get("note", ""), "pair_id": "w%02d" % r["idx"]}))
            st = i + 1
    return out


def gen_initial(text):
    out = []
    rr = context_readings(text)
    if len(rr) == len(text):
        for i, ch in enumerate(text):
            if ch in STOP or CHAR_FREQ.get(ch, 0) < 100: continue
            r = rr[i]; base = r[:-1] if r and r[-1].isdigit() else r
            first = base[:1]
            if not first: continue
            cands = [x for x in _INITIAL_CHAR.get(first, []) if x != ch and _INITIAL_LETTER.get(x, "") == first]
            # full pinyin must differ
            cands = [x for x in cands if _BASE_PY.get(x, "") != base]
            cands = sorted(set(cands), key=lambda x: -CHAR_FREQ.get(x, 0))[:10]
            for w in cands:
                if CHAR_FREQ.get(w, 0) < 20: continue
                out.append(_cand("initial", i, i + 1, ch, w,
                                 {"reading": r, "candidate_initial": first,
                                  "candidate_reading": CHAR_READINGS.get(w, ""),
                                  "subtype": "single"}))
    # word-level 简拼
    for w, s, e in jieba.tokenize(text):
        if len(w) < 2 or w not in WORDS: continue
        try:
            key = _WORD_INIT.get(w, "")
            py = _WORD_PY.get(w, "")
        except Exception: continue
        grp = WORDS_BY_INIT.get(key, [])
        if len(grp) < 2: continue
        for cand in grp[:12]:
            if cand == w or len(cand) != len(w): continue
            if _WORD_PY.get(cand, "") == py: continue
            out.append(_cand("initial", s, e, w, cand,
                             {"initials": key, "candidate_count": len(grp),
                              "word_freq": WORDS.get(w, 0), "candidate_freq": WORDS.get(cand, 0),
                              "subtype": "word"}))
    return out


GENS = {"homophone": gen_homophone, "near": gen_near, "shape": gen_shape, "ime": gen_ime, "word": gen_word, "initial": gen_initial}


# ------------------- independent acceptance -------------------

def _is_valid_word_after(text, start, end, wrong):
    """Would the newly created span coincide with a common dictionary word? (ambiguous -> reject)"""
    new = text[:start] + wrong + text[end:]
    for a in range(max(0, start - 2), min(len(new), end + 1)):
        for b in (a + 2, a + 3, a + 4):
            if b > len(new) or b - a > 4: continue
            if a == 0 or b == len(new): continue
            sub = new[a:b]
            if sub in FREQ and FREQ[sub] >= 50 and sub not in text[a:b]:
                return True
    return False


def accept_candidate(text, c, protects, seen_ok=None):
    """Return (bool, reason). protects from protection.detect(text)."""
    s, e = c["start"], c["end"]
    if not (0 <= s < e <= len(text)): return False, "span"
    if text[s:e] != c["correct"]: return False, "mismatch"
    if c["correct"] == c["wrong"]: return False, "nochange"
    for p in protects:
        if p["start"] < e and s < p["end"]: return False, "protected"
    if any(ch.isdigit() for ch in c["correct"] + c["wrong"]): return False, "digit"
    if len(c["correct"]) != len(c["wrong"]): return False, "length"
    if c["type"] in ("homophone", "near", "shape", "initial") and len(c["correct"]) == 1:
        if _is_valid_word_after(text, s, e, c["wrong"]): return False, "forms_valid_word"
    # homophone must have identical full toned reading
    if c["type"] == "homophone":
        if c["evidence"].get("reading") != c["evidence"].get("candidate_reading"): return False, "not_homophone"
    if c["type"] == "near":
        if c["evidence"].get("reading") == c["evidence"].get("candidate_reading"): return False, "not_near"
    if c["type"] == "initial":
        # verify initials equal and full pinyin different
        ev = c["evidence"]
        if ev.get("subtype") == "single":
            if _initial_letter(c["correct"]) != _initial_letter(c["wrong"]): return False, "not_initial"
        else:
            if _WORD_INIT.get(c["correct"], "") != _WORD_INIT.get(c["wrong"], ""): return False, "not_initial"
            if _WORD_PY.get(c["correct"], "") == _WORD_PY.get(c["wrong"], ""): return False, "same_pinyin"
    return True, "ok"


def generate_all(text):
    """Candidate pool for a sentence (all six, unfiltered)."""
    out = []
    for k, f in GENS.items():
        for c in f(text):
            c = dict(c); c["candidate_uid"] = sha(k + str(c["start"]) + str(c["end"]) + c["correct"] + c["wrong"])
            out.append(c)
    return out


if __name__ == "__main__":
    print(json.dumps({"char_freq": len(CHAR_FREQ), "homo_readings": len(_HOMO), "shape_chars": len(SHAPE),
                      "confusion": len(CONFUSION), "ime_keys": len(_IME), "initial_word_keys": len(WORDS_BY_INIT)}, ensure_ascii=False))
    t = "国家政务大数据平台已经按规定公开了相关信息，用户可以通过国家企业信用信息公示系统查询。"
    for k, f in GENS.items():
        cs = f(t)
        print(k, len(cs), (cs[0] if cs else None))
