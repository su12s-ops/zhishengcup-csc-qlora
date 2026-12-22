"""C2.1.1 contracts. Standard library only: no POS/BLAS/native worker pools."""
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / 'round3/C2/run_20261217_1247'
OLD = ROOT / 'round3/C2_1/run_20261217_1550'
SPLITS = ('train', 'validation', 'holdout')
TYPES = {'homophone', 'near', 'shape', 'ime', 'word', 'initial'}
BOOLS = ('reference_ok', 'input_needs_edit', 'every_change_necessary',
         'alternative_reasonable', 'error_real', 'scope_ok', 'label_ok', 'protected_true')
LEGACY_HASH_FIELDS = ('id', 'text_wrong_sha256', 'text_correct_sha256', 'blind_answer',
    'exact_match', 'reference_ok', 'input_needs_edit', 'every_change_necessary',
    'alternative_reasonable', 'error_real', 'scope_ok', 'label_ok', 'round2_decision', 'state')

def jl(p):
    return [json.loads(s) for s in Path(p).read_text('utf-8').splitlines() if s.strip()]

def dump(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', 'utf-8')

def write_jl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(''.join(json.dumps(x, ensure_ascii=False, separators=(',', ':')) + '\n' for x in rows), 'utf-8')

def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_text(t): return sha_bytes(t.encode('utf-8'))
def sha_file(p): return sha_bytes(Path(p).read_bytes())
def canonical(x): return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
def obj_hash(x): return sha_text(canonical(x))
def review_hash(r): return sha_text('|'.join(str(r[k]) for k in LEGACY_HASH_FIELDS))
def audit_hash(r): return obj_hash({k: v for k, v in r.items() if k != 'audit_sha256'})

def indexed(rows, label):
    result = {}
    for x in rows:
        if not isinstance(x.get('id'), str) or x['id'] in result:
            raise ValueError(label + ': missing/duplicate id')
        result[x['id']] = x
    return result

def source_rows():
    rows = []; splits = {}
    for split in SPLITS:
        part = jl(C2 / '11_release' / (split + '.jsonl'))
        for x in part: splits[x['id']] = split
        rows.extend(part)
    return indexed(rows, 'original samples'), indexed(jl(C2 / '11_release/metadata.jsonl'), 'original metadata'), splits

def bucket(n):
    for a, b in [(10,20),(21,30),(31,40),(41,50),(51,60),(61,70),(71,80)]:
        if a <= n <= b: return f'{a}-{b}'
    return None

def common_char(ch):
    # Conservative local eligibility rule, not an official rare-character definition.
    # GB2312 level 1 has 3755 characters. Apply ONLY to changed characters.
    try:
        b=ch.encode('gb2312')
        return len(b)==2 and b'\xb0\xa1' <= b <= b'\xd7\xf9'
    except UnicodeEncodeError:
        return False

def semantic_ok(r, clean):
    # Strict identity excludes strings, 0/1, null, missing values.
    if any(type(r.get(k)) is not bool for k in BOOLS): return False
    if r['reference_ok'] is not True or r['scope_ok'] is not True or r['protected_true'] is not False: return False
    if clean:
        return r['input_needs_edit'] is False and r['alternative_reasonable'] is False
    return (r['input_needs_edit'] is True and r['every_change_necessary'] is True
            and r['alternative_reasonable'] is False and r['error_real'] is True and r['label_ok'] is True)

def structural_errors(row, m):
    errors = []; c, w = row['text_correct'], row['text_wrong']
    if not bucket(len(c)): errors.append('length_range')
    if len(c) != len(w): return errors + ['length_changed']
    diff = [i for i in range(len(c)) if c[i] != w[i]]
    if any(not common_char(c[i]) or not common_char(w[i]) for i in diff): errors.append('non_common_edit')
    ev = m.get('events', [])
    if c == w:
        if ev or m.get('event_count') != 0: errors.append('clean_events')
        return errors
    if not 2 <= len(diff) <= 4: errors.append('diff_density')
    forward, inverse = list(c), list(w); used = set()
    for e in ev:
        a, b = e.get('start'), e.get('end')
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(c):
            errors.append('event_bounds'); continue
        if used.intersection(range(a,b)): errors.append('event_overlap')
        used.update(range(a,b))
        if e.get('type') not in TYPES: errors.append('event_type')
        if c[a:b] != e.get('correct') or w[a:b] != e.get('wrong'): errors.append('event_text')
        if len(e.get('correct','')) != len(e.get('wrong','')): errors.append('event_length')
        if any(not ('\u4e00' <= c[i] <= '\u9fff' and '\u4e00' <= w[i] <= '\u9fff') for i in range(a,b) if c[i] != w[i]):
            errors.append('non_han_change')
        forward[a:b] = e.get('wrong',''); inverse[a:b] = e.get('correct','')
    if ''.join(forward) != w or ''.join(inverse) != c: errors.append('event_replay')
    if not set(diff).issubset(used): errors.append('diff_coverage')
    if m.get('diff') != diff or m.get('diff_count') != len(diff): errors.append('diff_metadata')
    if m.get('event_count') != len(ev): errors.append('event_count')
    if m.get('run_count') != sum(1 for i in diff if i-1 not in diff): errors.append('run_count')
    return sorted(set(errors))

def validate_original(work):
    """Order is deliberate: stored raw review digest FIRST; never overwrite it."""
    errors = []
    raw_list = jl(work / 'inputs/original_review_ledger.jsonl')
    for r in raw_list:
        try:
            if r.get('review_evidence_sha256') != review_hash(r): errors.append(['original_review_hash', r.get('id')])
        except (KeyError, TypeError): errors.append(['original_review_schema', r.get('id')])
    if errors: return errors, {}, {}, {}, {}
    raw = indexed(raw_list, 'original ledger')
    rows, meta, splits = source_rows()
    if len(rows) != 1000 or set(rows) != set(raw) or set(meta) != set(rows): errors.append(['original_1000_coverage'])
    baseline = json.loads((work / '00_original_hashes_before.json').read_text('utf-8'))
    anchors = {x['path']: x['sha256'] for x in baseline['files']}
    required = [f'round3/C2/run_20261217_1247/11_release/{f}' for f in
                ['train.jsonl','validation.jsonl','holdout.jsonl','metadata.jsonl']]
    required.append('round3/C2_1/run_20261217_1550/16_review_ledger.jsonl')
    for rel in required:
        if rel not in anchors or sha_file(work / "inputs/original_review_ledger.jsonl" if rel.endswith("16_review_ledger.jsonl") else ROOT / rel) != anchors[rel]: errors.append(['origin_file_hash', rel])
    raw_anchor = anchors['round3/C2_1/run_20261217_1550/16_review_ledger.jsonl']
    if sha_file(work / 'inputs/original_review_ledger.jsonl') != raw_anchor: errors.append(['original_ledger_file_hash'])
    for i, r in raw.items():
        if i not in rows: continue
        row, m = rows[i], meta[i]
        for key in ('text_wrong','text_correct'):
            if r.get(key) != row[key] or r.get(key+'_sha256') != sha_text(row[key]) or m.get(key+'_sha256') != sha_text(row[key]):
                errors.append(['original_text_binding', i, key])
        if any(type(r.get(k)) is not bool for k in BOOLS): errors.append(['original_boolean_schema', i])
        if r.get('state') == 'accept_asis' and not semantic_ok(r, row['text_wrong'] == row['text_correct']):
            errors.append(['original_accept_fields', i])
        if r.get('split') != splits[i] or m.get('split') != splits[i]: errors.append(['original_split', i])
    return errors, raw, rows, meta, splits

def validate_audit(work, raw, rows, meta):
    errors = []; records = indexed(jl(work / '16_review_ledger.jsonl'), 'C211 ledger')
    cfg=json.loads((work/'05_audit_decisions.json').read_text('utf-8'))
    decisions_sha=sha_file(work/'05_audit_decisions.json')
    if set(records) != set(rows): errors.append(['audit_1000_coverage'])
    import c211_protection as P
    for i, r in records.items():
        if r.get('audit_sha256') != audit_hash(r): errors.append(['audit_hash', i])
        if r.get('decisions_sha256') != decisions_sha: errors.append(['audit_decisions_binding', i])
        if i not in rows or i not in raw: continue
        original, row = raw[i], rows[i]
        if r.get('original_review_sha256') != original['review_evidence_sha256'] or r.get('original_record_sha256') != obj_hash(original):
            errors.append(['audit_original_binding', i])
        for key in ('text_wrong','text_correct'):
            if r.get(key) != row[key] or r.get(key+'_sha256') != sha_text(row[key]): errors.append(['audit_text_binding', i, key])
        if any(type(r.get(k)) is not bool for k in BOOLS): errors.append(['audit_boolean_schema', i])
        if r.get('state') not in {'accept_asis','quarantine','reject'}: errors.append(['audit_state', i])
        if r.get('entity_review_complete') is not True: errors.append(['entity_review_missing', i])
        spans = P.detect(row['text_correct'], work)
        hits = P.changed_hits(row, spans)
        if spans != r.get('protected_spans') or hits != r.get('protected_hits'): errors.append(['protection_evidence_binding', i])
        structural = structural_errors(row, meta[i])
        numeric_hits = P.changed_hits(row, P.numeric_spans(row['text_correct'],spans))
        if structural != r.get('structural_errors') or numeric_hits != r.get('numeric_hits'): errors.append(['scope_evidence_binding', i])
        expected_issues=list(cfg['row_issues'].get(i,[]))
        ambiguous={frozenset(p) for p in cfg.get('ambiguous_lexical_pairs',[])}
        for e in meta[i]['events']:
            if frozenset((e['correct'],e['wrong'])) in ambiguous:
                expected_issues.append('合法词形或异形词存在歧义:'+e['correct']+'/'+e['wrong'])
        if r.get('additional_issues')!=expected_issues: errors.append(['audit_curation_binding',i])
        expected_fields={k:original[k] for k in BOOLS}
        expected_fields['scope_ok']=original['scope_ok'] and not (hits or structural or numeric_hits)
        expected_fields['protected_true']=original['protected_true'] or bool(hits)
        expected_fields['reference_ok']=original['reference_ok'] and not expected_issues
        for key,value in expected_fields.items():
            if r.get(key) is not value: errors.append(['audit_field_derivation',i,key])
        valid=original['state']=='accept_asis' and semantic_ok(expected_fields,row['text_wrong']==row['text_correct']) and not (expected_issues or structural or numeric_hits or hits)
        expected_state='accept_asis' if valid else ('quarantine' if original['state']=='pending' or expected_issues or any(p['source']=='unresolved_pattern' for p in hits) else 'reject')
        if r.get('state')!=expected_state: errors.append(['audit_state_derivation',i])
        if r.get('state') == 'accept_asis':
            if original['state'] != 'accept_asis': errors.append(['unreviewed_promotion', i])
            if not semantic_ok(r, row['text_wrong'] == row['text_correct']): errors.append(['accept_fields', i])
            if structural or hits or numeric_hits: errors.append(['accepted_scope_violation', i])
            if r.get('additional_issues'): errors.append(['accepted_unresolved_issue', i])
    return errors, records
