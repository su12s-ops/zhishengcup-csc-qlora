"""Evidence-backed entity spans, independent of sample IDs. No POS word blacklist."""
import json
import re

# Only a candidate: unresolved edited names force quarantine, never automatic acceptance.
ORG = re.compile(r'(?:国家|全国|中国|中央|中华人民共和国)[\u4e00-\u9fff]{0,20}?(?:委员会|管理总局|管理局|研究院|科学院|大学|银行|政府|协会|组织|平台|系统|共产党)')
MEMORIAL = re.compile(r'[\u4e00-\u9fff]{2,8}纪念(?:馆|堂|公园)')
PLACE_CONTEXT = re.compile(r'(?:位于|前往|抵达)([\u4e00-\u9fff]{2,6}?(?:省|市|县|镇|乡))')
PERSON_CONTEXT = re.compile(r'(?:记者|教授|博士|作者|市长|院长)([\u4e00-\u9fff]{2,4}?)(?=表示|指出|认为|说|来到)')
NUMBER = re.compile(r'(?:[0-9０-９]+(?:[.．][0-9０-９]+)?|[零〇一二三四五六七八九十百千万亿两]+(?:分之[零〇一二三四五六七八九十百千万亿两]+)?)(?:多|余|半)?(?:个百分点|平方米|立方米|百分之|千米|公里|公斤|千克|厘米|毫米|分钟|小时|个月|岁|年|月|日|天|元|分|米|吨|人|个|条|项|份|名|次|章|间|部|头|艘|门|种|级|所|位|%|％)?|几(?:分钟|小时|个月|天|年|月|日|元|人|个|条|项|份|名|次|部|间|种)')

def occurrences(text, word, kind, source):
    result = []; start = text.find(word)
    while start >= 0:
        result.append({'start': start, 'end': start+len(word), 'text': word, 'kind': kind, 'source': source})
        start = text.find(word, start+1)
    return result

def detect(text, work):
    cfg = json.loads((work / '05_audit_decisions.json').read_text('utf-8'))
    spans = []
    for kind, names in cfg['entities'].items():
        for name in names: spans.extend(occurrences(text, name, kind, 'curated_entity'))
    for cases in cfg.get('context_entities',{}).values():
        for case in cases:
            if case['context'] in text:
                spans.extend(occurrences(text,case['text'],case['kind'],'context_review'))
    for pattern,kind in [(PLACE_CONTEXT,'place_candidate'),(PERSON_CONTEXT,'person_candidate')]:
        for m in pattern.finditer(text):
            a,b=m.span(1)
            if any(p['start']<=a and p['end']>=b for p in spans): continue
            spans.append({'start':a,'end':b,'text':text[a:b],'kind':kind,'source':'unresolved_pattern'})
    # Broad suffix matches are candidates; explicit contextual common phrases may resolve them.
    for pattern, kind in [(ORG,'organization_candidate'), (MEMORIAL,'memorial_candidate')]:
        for m in pattern.finditer(text):
            if any(p['end'] == m.end() and p['source'] == 'curated_entity' for p in spans): continue
            if m.group() in cfg.get('common_pattern_exceptions', []): continue
            spans.append({'start': m.start(), 'end': m.end(), 'text': m.group(), 'kind': kind, 'source': 'unresolved_pattern'})
    return sorted(spans, key=lambda x: (x['start'],x['end'],x['kind'],x['source']))

def numeric_spans(text, entity_spans=None):
    # Chinese numeral homographs (一旦/一般/一起/统一/千万不能 etc.) are not numeric.
    spans = []
    for m in NUMBER.finditer(text):
        s = m.group(); a,b = m.span()
        # Numeral-looking characters inside an identified proper name are name
        # evidence, not numeric evidence (e.g. 千 in 杉原千亩).
        if any(p['start']<=a and p['end']>=b and p['source']!='unresolved_pattern' for p in (entity_spans or [])): continue
        if s == '十分' and not text[b:].startswith('之'): continue
        if s == '零' and text[max(0,a-3):b] == '化整为零': continue
        if s == '零' and text[b:b+1] in '散星售件工钱碎': continue
        if s == '一' and text[b:b+1] in '度下方': continue
        if s in {'万','一'} and (text[max(0,a-1):b+1].find('万一')>=0): continue
        if s in {'一','万','千','亿','两','十','百','零','三','四','五','六','七','八','九','二'}:
            # Keep only clear numeric context; avoid indiscriminate single-character bans.
            if b < len(text) and text[b] in '般旦起直致定样切边心共经再生': continue
            if a > 0 and text[a-1] in '统唯合进逐任不同': continue
            if s == '两' and b < len(text) and text[b] in '院岸端': continue
        spans.append({'start':a, 'end':b, 'text':s, 'kind':'number_or_unit', 'source':'numeric_context'})
    return spans

def changed_hits(row, spans):
    c,w = row['text_correct'],row['text_wrong']
    if len(c) != len(w): return [{'error':'unequal_length'}]
    diff = {i for i,(a,b) in enumerate(zip(c,w)) if a != b}
    return [dict(p, changed_positions=sorted(diff.intersection(range(p['start'],p['end']))))
            for p in spans if diff.intersection(range(p['start'],p['end']))]
