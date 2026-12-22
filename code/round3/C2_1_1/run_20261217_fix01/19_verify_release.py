"""Independent release reader: current text == raw source == raw review == new audit."""
import argparse
import json
import uuid
from pathlib import Path
from collections import Counter
import c211_common as C
import c211_protection as P

def verify(work,release,run_id):
    errors,raw,source,source_meta,splits=C.validate_original(work)
    audits={}
    if not errors:
        more,audits=C.validate_audit(work,raw,source,source_meta); errors.extend(more)
    if errors: return {'run_id':run_id,'status':'failed','errors':errors,'hard_error_count':len(errors)}
    man=json.loads((release/'accepted_manifest.json').read_text('utf-8'))
    required={'train.jsonl','validation.jsonl','holdout.jsonl','metadata.jsonl'}
    if set(man.get('files',{}))!=required: errors.append(['manifest_file_set'])
    for fn in required:
        if C.sha_file(release/fn)!=man['files'].get(fn): errors.append(['manifest_hash',fn])
    for key,fn in [('original_ledger_sha256','inputs/original_review_ledger.jsonl'),('audit_ledger_sha256','16_review_ledger.jsonl'),('decisions_sha256','05_audit_decisions.json')]:
        if man.get(key)!=C.sha_file(work/fn): errors.append(['manifest_evidence_binding',key])
    parts={s:C.jl(release/(s+'.jsonl')) for s in C.SPLITS}
    allrows=[x for part in parts.values() for x in part]
    rows=C.indexed(allrows,'release'); meta=C.indexed(C.jl(release/'metadata.jsonl'),'release metadata')
    accepted={i for i,r in audits.items() if r['state']=='accept_asis'}
    if set(rows)!=accepted or set(meta)!=accepted: errors.append(['release_accepted_set'])
    if man.get('n')!=len(rows) or man.get('input_n')!=1000 or man.get('gap_to_1000')!=1000-len(rows) or man.get('partial') is not True:
        errors.append(['manifest_counts'])
    documents={}
    for fn in ['documents_wiki.jsonl','documents_web.jsonl']:
        documents.update({x['doc_id']:x for x in C.jl(C.C2/'03_collection'/fn)})
    snapshot_hashes={}; split_docs={s:set() for s in C.SPLITS}
    for s,part in parts.items():
        if man.get('by_split',{}).get(s)!=len(part): errors.append(['split_count',s])
        for x in part:
            i=x['id']
            if i not in source or i not in raw or i not in audits or i not in meta:
                errors.append(['unknown_id',i]); continue
            original,lr,ar,m=source[i],raw[i],audits[i],meta[i]
            if set(x)!={'id','text_wrong','text_correct'}: errors.append(['release_fields',i])
            for key in ('text_wrong','text_correct'):
                h=C.sha_text(x[key])
                if x[key]!=original[key] or x[key]!=lr[key] or x[key]!=ar[key]: errors.append(['release_text_origin_ledger',i,key])
                if h!=lr[key+'_sha256'] or h!=ar[key+'_sha256'] or h!=m.get(key+'_sha256') or h!=source_meta[i][key+'_sha256']:
                    errors.append(['release_hash_origin_ledger',i,key])
            if m.get('audit_sha256')!=ar['audit_sha256'] or m.get('original_review_sha256')!=lr['review_evidence_sha256'] or m.get('original_record_sha256')!=C.obj_hash(lr):
                errors.append(['release_review_binding',i])
            if m.get('audit_status')!='c211_accepted' or ar['state']!='accept_asis' or not C.semantic_ok(ar,x['text_wrong']==x['text_correct']):
                errors.append(['release_accept_fields',i])
            # Preserve original events/provenance; only output bookkeeping may differ.
            for key,value in source_meta[i].items():
                if key not in {'bucket','audit_status','protected_spans'} and m.get(key)!=value: errors.append(['source_metadata_binding',i,key])
            if m.get('split')!=s or splits[i]!=s: errors.append(['split_binding',i])
            if m.get('bucket')!=C.bucket(len(x['text_correct'])): errors.append(['bucket',i])
            for tag in C.structural_errors(x,m): errors.append([tag,i])
            if P.changed_hits(x,P.detect(x['text_correct'],work)): errors.append(['protected_name_edit',i])
            if P.changed_hits(x,P.numeric_spans(x['text_correct'],P.detect(x['text_correct'],work))): errors.append(['number_unit_edit',i])
            d=documents.get(m['doc_id']); split_docs[s].add(m['doc_id'])
            if not d: errors.append(['source_document',i]); continue
            sp=(C.C2/d['snapshot_path']).resolve()
            if not sp.is_relative_to(C.C2.resolve()): errors.append(['snapshot_path',i]); continue
            if sp not in snapshot_hashes: snapshot_hashes[sp]=C.sha_file(sp)
            if m['snapshot_sha256']!=d['snapshot_sha256'] or m['snapshot_sha256']!=snapshot_hashes[sp]: errors.append(['snapshot_hash',i])
    for field in ('text_wrong','text_correct'):
        if len({x[field] for x in allrows})!=len(allrows): errors.append(['duplicate_exact',field])
    for a,b in [('train','validation'),('train','holdout'),('validation','holdout')]:
        if split_docs[a]&split_docs[b]: errors.append(['document_leak',a,b])
        if {x[k] for x in parts[a] for k in ('text_wrong','text_correct')}&{x[k] for x in parts[b] for k in ('text_wrong','text_correct')}:
            errors.append(['cross_exact',a,b])
    return {'run_id':run_id,'release_run_id':man.get('run_id'),'status':'passed' if not errors else 'failed',
            'errors':errors,'hard_error_count':len(errors),'n':len(rows),'by_split':{s:len(p) for s,p in parts.items()},
            'wrong_rows':sum(x['text_wrong']!=x['text_correct'] for x in allrows),
            'correct_rows':sum(x['text_wrong']==x['text_correct'] for x in allrows),
            'events_by_type':dict(Counter(e['type'] for m in meta.values() for e in m['events'])),
            'manifest_sha256':C.sha_file(release/'accepted_manifest.json')}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--work',type=Path,default=C.HERE); ap.add_argument('--release',type=Path,required=True)
    ap.add_argument('--run-id',default=uuid.uuid4().hex); ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args(); a.report.unlink(missing_ok=True)
    try: result=verify(a.work.resolve(),a.release.resolve(),a.run_id)
    except Exception as e: result={'run_id':a.run_id,'status':'failed','errors':[['exception',repr(e)]],'hard_error_count':1}
    C.dump(a.report,result); print(json.dumps({k:v for k,v in result.items() if k!='errors'},ensure_ascii=False))
    raise SystemExit(0 if result['status']=='passed' else 1)
