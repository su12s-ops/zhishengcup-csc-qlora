"""Unchanged three independent duplicate thresholds; pure Python normalized Indel ratio."""
import argparse
import json
import re
import unicodedata
from pathlib import Path
import c211_common as C

MASK_RE=re.compile('市级以上|省级以上|县级以上|各级|[一二三四五六七八九十百千万]+|市场监督管理|行业主管|行政主管|主管|监督管理|行政管理|监督检查|监督工作|人民政府|管理部门|有关部门|相关部门|有关单位|生产经营单位|工作机构|经办机构|工作人员|从业人员|相关人员|申请人|当事人|经营者|保险公司|证券公司|金融机构|代理机构|评估机构|申请机构|服务机构|生产企业|管理机构|有关规定|相关规定|有关要求|法律法规|行政法规')
THRESH={'orig':78,'mask':82,'jac3':0.48}

def norm(t): return re.sub('[^一-龥a-z0-9]','',unicodedata.normalize('NFKC',t).lower())
def triggers(orig,masked,jac): return [k for k,yes in [('orig',orig>=78),('mask',masked>=82),('jac3',jac>=0.48)] if yes]

def prepare(s,alphabet):
    masks={};unique_bits=0
    for i,ch in enumerate(s):
        masks[ch]=masks.get(ch,0)|(1<<i)
        unique_bits |= 1 << alphabet.setdefault(ch,len(alphabet))
    return s,masks,unique_bits,len(s)-len(masks)

def indel_ratio(a,b,cutoff=0):
    """Exact 200*LCS/(len(a)+len(b)), the same score as fuzz.ratio.

    The upper bound only skips pairs mathematically unable to reach cutoff.
    It never changes the three thresholds or introduces a joint prerequisite.
    """
    s,ma,ua,da=a;t,mb,ub,db=b;total=len(s)+len(t)
    if not total: return 100.0
    upper=min(len(s),len(t),(ua&ub).bit_count()+min(da,db))
    if 200*upper < cutoff*total: return 0.0
    # Bit-parallel exact LCS; precomputed occurrence masks avoid quadratic tables.
    if len(s)>len(t): s,t=t,s;mb=ma
    state=0
    for ch in s:
        x=mb.get(ch,0)|state
        state=x & ~(x-((state<<1)|1))
    score=200*state.bit_count()/total
    return score if score>=cutoff else 0.0

def check(release,run_id):
    texts=[]
    for s in C.SPLITS:
        for r in C.jl(release/(s+'.jsonl')):
            for field in ['text_wrong','text_correct']: texts.append((s,r['id'],field,r[field]))
    for r in C.jl(C.ROOT/'data/dev.jsonl'):
        for field in ['text_wrong','text_correct']: texts.append(('dev',r['id'],field,r[field]))
    ns=[norm(x[3]) for x in texts];ms=[MASK_RE.sub('@',x) for x in ns]
    alphabet={};ps=[prepare(s,alphabet) for s in ns];pm=[prepare(s,alphabet) for s in ms]
    vocab={};bits=[]
    for s in ns:
        value=0
        for k in range(len(s)-2): value |= 1 << vocab.setdefault(s[k:k+3],len(vocab))
        bits.append(value)
    hits=[];checked=0;skipped=0
    for i in range(len(texts)):
        for j in range(i+1,len(texts)):
            if texts[i][0:2]==texts[j][0:2]: skipped+=1;continue
            checked+=1
            o=indel_ratio(ps[i],ps[j],78);m=indel_ratio(pm[i],pm[j],82)
            jac=(bits[i]&bits[j]).bit_count()/max(1,(bits[i]|bits[j]).bit_count())
            ts=triggers(o,m,jac)
            if ts: hits.append({'a':texts[i][:3],'b':texts[j][:3],'orig':o,'mask':m,'jac3':jac,'triggers':ts})
    return {'run_id':run_id,'status':'failed' if hits else 'passed','errors':[] if not hits else [['near_duplicates',len(hits)]],
            'pairs_evaluated':checked,'self_pairs_skipped':skipped,'thresholds':THRESH,'hits':len(hits),'details':hits,
            'implementation':'Pure Python bit-parallel LCS; normalized Indel ratio, no third-party native modules'}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--release',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--run-id',required=True)
    a=ap.parse_args();a.report.unlink(missing_ok=True)
    try: result=check(a.release,a.run_id)
    except Exception as e: result={'run_id':a.run_id,'status':'failed','errors':[['exception',repr(e)]]}
    C.dump(a.report,result);print(json.dumps({k:v for k,v in result.items() if k!='details'},ensure_ascii=False))
    raise SystemExit(0 if result['status']=='passed' else 1)
