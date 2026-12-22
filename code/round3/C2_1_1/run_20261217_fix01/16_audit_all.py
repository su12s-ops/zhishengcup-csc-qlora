"""Separate evidence producer. Reaudits original 1000, never the historical 745 export."""
import argparse
import json
from collections import Counter
from pathlib import Path
import c211_common as C
import c211_protection as P

def build(work):
    errors, raw, rows, meta, splits = C.validate_original(work)
    if errors: return {'errors':errors, 'n':0}
    cfg = json.loads((work / '05_audit_decisions.json').read_text('utf-8'))
    if cfg['reviewed_ranges'] != [[0,1000]]: raise ValueError('Incomplete full-input review')
    result = []
    for i in sorted(rows):
        x, old, m = rows[i], raw[i], meta[i]
        r = {k: old[k] for k in C.BOOLS}
        r.update(x)
        r.update({k: C.sha_text(x[k[:-7]]) for k in ['text_wrong_sha256','text_correct_sha256']})
        r.update(version='C2.1.1', original_state=old['state'], split=splits[i],
                 original_review_sha256=old['review_evidence_sha256'], original_record_sha256=C.obj_hash(old),
                 original_reason=old['reason'], entity_review_complete=True,
                 protected_spans=P.detect(x['text_correct'],work),
                 structural_errors=C.structural_errors(x,m),
                 numeric_hits=P.changed_hits(x,P.numeric_spans(x['text_correct'],P.detect(x['text_correct'],work))),
                 additional_issues=cfg['row_issues'].get(i,[]),
                 decisions_sha256=C.sha_file(work / '05_audit_decisions.json'))
        r['protected_hits'] = P.changed_hits(x,r['protected_spans'])
        ambiguous={frozenset(p) for p in cfg.get('ambiguous_lexical_pairs',[])}
        r['additional_issues']=list(r['additional_issues'])
        for e in m['events']:
            if frozenset((e['correct'],e['wrong'])) in ambiguous:
                r['additional_issues'].append('合法词形或异形词存在歧义:'+e['correct']+'/'+e['wrong'])
        if r['protected_hits']: r['protected_true'] = True
        if r['protected_hits'] or r['numeric_hits'] or r['structural_errors']: r['scope_ok'] = False
        if r['additional_issues']: r['reference_ok'] = False
        reasons = []
        if old['state'] != 'accept_asis': reasons.append('historical_unresolved:'+old['state'])
        if r['protected_true']: reasons.append('protected_name_edit')
        if r['numeric_hits']: reasons.append('number_unit_edit')
        reasons.extend(r['structural_errors'])
        reasons.extend(r['additional_issues'])
        valid = old['state'] == 'accept_asis' and C.semantic_ok(r,x['text_wrong']==x['text_correct']) and not reasons
        r['state'] = 'accept_asis' if valid else ('quarantine' if old['state']=='pending' or r['additional_issues'] or any(p['source']=='unresolved_pattern' for p in r['protected_hits']) else 'reject')
        r['reasons'] = reasons
        r['audit_sha256'] = C.audit_hash(r)
        result.append(r)
    C.write_jl(work / '16_review_ledger.jsonl',result)
    report = {'errors':[], 'n':len(result), 'source':'C2 original 1000, all three splits',
              'states':dict(Counter(x['state'] for x in result)),
              'protected_hit_rows':[r['id'] for r in result if r['protected_hits']],
              'numeric_hit_rows':[r['id'] for r in result if r['numeric_hits']],
              'additional_issue_rows':[r['id'] for r in result if r['additional_issues']],
              'ledger_sha256':C.sha_file(work / '16_review_ledger.jsonl'),
              'method':'Original AI semantic evidence revalidated; new full scope/entity/structure pass. No new blind model inference.'}
    C.dump(work / '16_audit_summary.json',report)
    return report

if __name__ == '__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--work',type=Path,default=C.HERE); args=ap.parse_args()
    report=build(args.work.resolve()); print(json.dumps({k:v for k,v in report.items() if not k.endswith('_rows')},ensure_ascii=False))
    raise SystemExit(bool(report['errors']))
