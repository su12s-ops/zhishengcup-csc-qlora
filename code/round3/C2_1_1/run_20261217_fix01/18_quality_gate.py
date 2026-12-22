"""Read-only evidence validation before any export. No signing or ledger rewriting."""
import argparse
import json
import uuid
from pathlib import Path
import c211_common as C

def gate(work, release, run_id):
    errors, raw, rows, meta, splits = C.validate_original(work)
    audits = {}
    if not errors:
        more,audits=C.validate_audit(work,raw,rows,meta); errors.extend(more)
    if errors: return {'run_id':run_id,'status':'failed','errors':errors,'hard_error_count':len(errors),'exported':False}
    if release.exists(): raise FileExistsError('Refusing to reuse an existing release directory')
    release.mkdir(parents=True)
    accepted={i for i,r in audits.items() if r['state']=='accept_asis'}
    by_split={s:[rows[i] for i in sorted(accepted) if splits[i]==s] for s in C.SPLITS}
    outmeta=[]
    for i in sorted(accepted):
        m=dict(meta[i]); r=audits[i]
        m.update(bucket=C.bucket(len(rows[i]['text_correct'])), audit_status='c211_accepted',
                 original_review_sha256=raw[i]['review_evidence_sha256'],
                 audit_sha256=r['audit_sha256'], original_record_sha256=C.obj_hash(raw[i]),
                 protected_spans=r['protected_spans'])
        outmeta.append(m)
    for s,part in by_split.items(): C.write_jl(release / (s+'.jsonl'),part)
    C.write_jl(release / 'metadata.jsonl',outmeta)
    files={f:C.sha_file(release/f) for f in ['train.jsonl','validation.jsonl','holdout.jsonl','metadata.jsonl']}
    manifest={'version':'C2.1.1','run_id':run_id,'partial':True,'n':len(accepted),'input_n':len(rows),
              'gap_to_1000':1000-len(accepted),'by_split':{s:len(v) for s,v in by_split.items()},
              'files':files, 'original_ledger_sha256':C.sha_file(work/'inputs/original_review_ledger.jsonl'),
              'audit_ledger_sha256':C.sha_file(work/'16_review_ledger.jsonl'),
              'decisions_sha256':C.sha_file(work/'05_audit_decisions.json')}
    C.dump(release/'accepted_manifest.json',manifest)
    readback=[x for s in C.SPLITS for x in C.jl(release/(s+'.jsonl'))]
    if {x['id'] for x in readback} != accepted or len(readback)!=len(accepted): errors.append(['readback_ids'])
    for x in readback:
        if x != rows[x['id']]: errors.append(['readback_text',x['id']])
    result={'run_id':run_id,'status':'passed' if not errors else 'failed','errors':errors,
            'hard_error_count':len(errors),'exported':not errors,'n':len(accepted),
            'by_split':manifest['by_split'],'manifest_sha256':C.sha_file(release/'accepted_manifest.json')}
    # Unique current-run marker; no marker is written at all on failure.
    if not errors: C.dump(release.parent/'18_quality_gate.OK',result)
    return result

if __name__ == '__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--work',type=Path,default=C.HERE)
    ap.add_argument('--release',type=Path); ap.add_argument('--run-id',default=uuid.uuid4().hex); ap.add_argument('--report',type=Path)
    a=ap.parse_args(); release=a.release or a.work/'executions'/a.run_id/'release'
    report=a.report or release.parent/'gate_report.json'
    # Erase only this explicitly named report/marker before starting, never consult it as input.
    report.unlink(missing_ok=True); (release.parent/'18_quality_gate.OK').unlink(missing_ok=True)
    try: result=gate(a.work.resolve(),release.resolve(),a.run_id)
    except Exception as e: result={'run_id':a.run_id,'status':'failed','errors':[['exception',repr(e)]],'hard_error_count':1,'exported':False}
    C.dump(report,result); print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(0 if result['status']=='passed' else 1)
