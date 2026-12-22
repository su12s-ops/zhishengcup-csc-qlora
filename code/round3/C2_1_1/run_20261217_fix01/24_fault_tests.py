"""Real subprocess fault injections, only in persistent C2.1.1 fixtures."""
import importlib.util
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
import c211_common as C

def load(name):
    spec=importlib.util.spec_from_file_location(name,C.HERE/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def fixture(base,name):
    d=base/name;d.mkdir();work=d/'work';work.mkdir()
    shutil.copytree(C.HERE/'inputs',work/'inputs')
    for fn in ['00_original_hashes_before.json','05_audit_decisions.json','16_review_ledger.jsonl']: shutil.copy2(C.HERE/fn,work/fn)
    return d,work

def call(d,work,script,release,expected):
    nonce=uuid.uuid4().hex;report=d/'current_report.json'
    command=[sys.executable,'-X','utf8','-B',str(C.HERE/script),'--work',str(work),'--release',str(release),'--report',str(report),'--run-id',nonce]
    before=C.sha_file(work/'inputs/original_review_ledger.jsonl')
    p=subprocess.run(command,capture_output=True,timeout=60)
    (d/'stdout.log').write_bytes(p.stdout);(d/'stderr.log').write_bytes(p.stderr)
    result=json.loads(report.read_text('utf-8')) if report.exists() else {}
    tags={e[0] for e in result.get('errors',[])}
    record={'command':command,'returncode':p.returncode,'report':str(report.relative_to(C.HERE)),
            'error_tags':sorted(tags),'raw_ledger_unchanged_by_gate':before==C.sha_file(work/'inputs/original_review_ledger.jsonl'),
            'marker_exists':(release.parent/'18_quality_gate.OK').exists(),
            'passed':p.returncode!=0 and bool(tags.intersection(expected)) and result.get('run_id')==nonce and before==C.sha_file(work/'inputs/original_review_ledger.jsonl')}
    C.dump(d/'execution.json',record);return record

def main():
    base=C.HERE/'fault_tests'/uuid.uuid4().hex;base.mkdir(parents=True,exist_ok=False);results=[]
    # 1a: raw input contradicts accept; sign with the legacy producer formula so this
    # tests fields independently of digest corruption. External original anchor also catches it.
    d,w=fixture(base,'01_raw_scope_false_accept');arr=C.jl(w/'inputs/original_review_ledger.jsonl')
    r=next(x for x in arr if x['id']=='C2-0004');r['scope_ok']=False;r['review_evidence_sha256']=C.review_hash(r)
    C.write_jl(w/'inputs/original_review_ledger.jsonl',arr)
    results.append(dict(case=d.name,**call(d,w,'18_quality_gate.py',d/'release',{'original_accept_fields'})))
    # 1b: the new ledger also cannot use accept to override explicit scope false.
    d,w=fixture(base,'01b_audit_scope_false_accept');arr=C.jl(w/'16_review_ledger.jsonl')
    r=next(x for x in arr if x['id']=='C2-0004');r['scope_ok']=False;r['audit_sha256']=C.audit_hash(r)
    C.write_jl(w/'16_review_ledger.jsonl',arr)
    results.append(dict(case=d.name,**call(d,w,'18_quality_gate.py',d/'release',{'accept_fields'})))
    # 2: only the stored original review hash is corrupted; no semantic alteration.
    d,w=fixture(base,'02_raw_review_hash');arr=C.jl(w/'inputs/original_review_ledger.jsonl')
    next(x for x in arr if x['id']=='C2-0004')['review_evidence_sha256']='0'*64
    C.write_jl(w/'inputs/original_review_ledger.jsonl',arr)
    results.append(dict(case=d.name,**call(d,w,'18_quality_gate.py',d/'release',{'original_review_hash'})))
    # 3: change BOTH current sides outside event spans, update metadata and manifest;
    # both audit ledgers are byte-identical. This reproduces the independent-review attack.
    d,w=fixture(base,'03_release_resigned_manifest');rel=d/'release';shutil.copytree(C.HERE/'release',rel)
    before={fn:C.sha_file(w/fn) for fn in ['inputs/original_review_ledger.jsonl','16_review_ledger.jsonl']}
    rows=C.jl(rel/'train.jsonl');meta=C.jl(rel/'metadata.jsonl');r=next(x for x in rows if x['id']=='C2-0005');m=next(x for x in meta if x['id']==r['id'])
    position=next(i for i,ch in enumerate(r['text_correct']) if '\u4e00'<=ch<='\u9fff' and not any(e['start']<=i<e['end'] for e in m['events']))
    for key in ['text_wrong','text_correct']:
        r[key]=r[key][:position]+'甲'+r[key][position+1:];m[key+'_sha256']=C.sha_text(r[key])
    C.write_jl(rel/'train.jsonl',rows);C.write_jl(rel/'metadata.jsonl',meta)
    man=json.loads((rel/'accepted_manifest.json').read_text('utf-8'))
    man['files']={f:C.sha_file(rel/f) for f in man['files']};C.dump(rel/'accepted_manifest.json',man)
    record=call(d,w,'19_verify_release.py',rel,{'release_text_origin_ledger','release_hash_origin_ledger'})
    record['audit_ledgers_unchanged']=all(C.sha_file(w/f)==h for f,h in before.items())
    record['manifest_current']=all(C.sha_file(rel/f)==h for f,h in man['files'].items())
    record['passed'] &= record['audit_ledgers_unchanged'] and record['manifest_current']
    results.append(dict(case=d.name,**record));C.dump(d/'execution.json',record)
    # 4: force the actual C2-0426 name corruption through an apparently accepting new
    # audit, with valid new digest. Independent current-text protection must still block it.
    d,w=fixture(base,'04_proper_name_forced_accept');arr=C.jl(w/'16_review_ledger.jsonl')
    r=next(x for x in arr if x['id']=='C2-0426');r.update(state='accept_asis',scope_ok=True,protected_true=False)
    r['audit_sha256']=C.audit_hash(r);C.write_jl(w/'16_review_ledger.jsonl',arr)
    results.append(dict(case=d.name,**call(d,w,'18_quality_gate.py',d/'release',{'accepted_scope_violation'})))
    # Strict booleans and text-hash binding tests cover additional bypass surfaces.
    for value,label in [('true','string_true'),(1,'integer_one'),(None,'null')]:
        d,w=fixture(base,'extra_bool_'+label);arr=C.jl(w/'16_review_ledger.jsonl')
        r=next(x for x in arr if x['id']=='C2-0004');r['scope_ok']=value;r['audit_sha256']=C.audit_hash(r)
        C.write_jl(w/'16_review_ledger.jsonl',arr)
        results.append(dict(case=d.name,**call(d,w,'18_quality_gate.py',d/'release',{'audit_boolean_schema','accept_fields'})))
    d,w=fixture(base,'extra_audit_text_hash');arr=C.jl(w/'16_review_ledger.jsonl')
    r=next(x for x in arr if x['id']=='C2-0004');r['text_correct_sha256']='1'*64;r['audit_sha256']=C.audit_hash(r)
    C.write_jl(w/'16_review_ledger.jsonl',arr)
    results.append(dict(case=d.name,**call(d,w,'18_quality_gate.py',d/'release',{'audit_text_binding'})))
    # 5: actual child programs exercise the same report consumer as 27_reproduce.
    coordinator=load('27_reproduce')
    for mode in ['no_report','old_nonce','native_exit']:
        d=base/('05_stale_'+mode);d.mkdir();nonce=uuid.uuid4().hex;report=d/'verification_report.json'
        C.dump(report,{'run_id':'OLD_RUN','status':'passed','errors':[],'hard_error_count':0})
        C.dump(d/'18_quality_gate.OK',{'run_id':'OLD_RUN','status':'passed'})
        (d/'FINAL_REPORT.md').write_text('OLD SUCCESS','utf-8')
        stub=d/'fault_child.py'
        stub.write_text("import json,sys,ctypes\nfrom pathlib import Path\np=Path(sys.argv[1]);mode=sys.argv[2]\nif mode=='old_nonce': p.write_text(json.dumps({'run_id':'OLD_RUN','status':'passed','errors':[]}))\nif mode=='native_exit':\n p.write_text(json.dumps({'run_id':sys.argv[3],'status':'passed','errors':[]}))\n ctypes.windll.kernel32.ExitProcess(0xC0000005)\n",'utf-8')
        command=[sys.executable,'-B',str(stub),str(report),mode,nonce]
        record=coordinator.run_stage(command,report,nonce,d,'freshness',timeout=30)
        # Inversion: negative test passes iff coordinator rejected the subprocess.
        record['coordinator_accepted']=record['passed'];record['passed']=record['passed'] is False
        results.append(dict(case=d.name,**record));C.dump(d/'execution.json',record)
    # Report generator itself must replace preseeded old successes with failure.
    d=base/'06_stale_final_reports';d.mkdir()
    names=['FIX_REPORT.md','GATE_TEST_REPORT.md','DATA_AUDIT_REPORT.md','REPRODUCE_REPORT.md','FINAL_REPORT.md']
    for name in names: (d/name).write_text('OLD_RUN_SUCCESS','utf-8')
    C.dump(d/'REPORT_STATUS.json',{'status':'passed','evidence_run_id':'OLD_RUN'})
    command=[sys.executable,'-X','utf8','-B',str(C.HERE/'35_generate_reports.py'),'--work',str(d),'--evidence-run','MISSING_CURRENT_RUN']
    p=subprocess.run(command,capture_output=True,timeout=30)
    (d/'stdout.log').write_bytes(p.stdout);(d/'stderr.log').write_bytes(p.stderr)
    status=json.loads((d/'REPORT_STATUS.json').read_text('utf-8'))
    stale_absent=all('OLD_RUN_SUCCESS' not in (d/name).read_text('utf-8') and '失败' in (d/name).read_text('utf-8') for name in names)
    record={'case':d.name,'command':command,'returncode':p.returncode,'passed':p.returncode!=0 and status['status']=='failed' and stale_absent,
            'five_old_reports_replaced_with_failure':stale_absent}
    results.append(record);C.dump(d/'execution.json',record)
    result={'n':len(results),'passed':sum(x['passed'] for x in results),'results':results,
            'code_sha256':{p.name:C.sha_file(p) for p in C.HERE.glob('*.py')}}
    C.dump(base/'results.json',result);C.dump(C.HERE/'24_fault_tests_results.json',dict(result,directory=str(base.relative_to(C.HERE))))
    print(json.dumps({'n':result['n'],'passed':result['passed']},ensure_ascii=False))
    return 0 if result['n']==result['passed'] else 1

if __name__=='__main__': raise SystemExit(main())
