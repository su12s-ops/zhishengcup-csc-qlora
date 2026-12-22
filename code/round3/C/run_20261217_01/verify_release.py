# -*- coding: utf-8 -*-
"""独立终审：直接读取 release/ 下的最终文件与配套文件，重算全部统计并重放替换记录。"""
import json,sys,re,statistics,unicodedata,hashlib,collections
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent; R=HERE.parents[2]; REL=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE/'release'
cfg=json.loads((HERE/'config.json').read_text('utf8'))
SCENES=list(cfg['scenes']);TYPES=list(cfg['types']);COMBOS=list(cfg['combinations']);DIFFS=cfg['difficulty'];LENB=cfg['lengths']
def rd(p):return [json.loads(l) for l in Path(p).read_text('utf-8-sig').splitlines() if l.strip()]
def sha(b):return sha256(b).hexdigest()
def norm(t):return re.sub('[^一-龥a-z0-9]','',unicodedata.normalize('NFKC',t).lower())
from rapidfuzz.fuzz import ratio
def grams(t):
 s=set()
 for i in range(len(t)-2):s.add(t[i:i+3])
 return s
def jac(a,b):
 A,B=grams(a),grams(b);return len(A&B)/len(A|B) if A|B else 0
def level(types,ds):
 if not ds:return '正确'
 if len(types)>=3 and ds[-1]-ds[0]>=28:return '长距混合'
 if types<={'word','ime','initial'}:return '语境实词'
 if types<={'shape'} or types<={'homophone'}:return '明显错字'
 return '一般音形'
def combo_of(events):
 if not events:return '正确'
 if len(set(e['rule'] for e in events))<len(events):return '重复'
 if len(events)==1:return '单词'
 return ['','同类','两类','多类'][min(3,len(set(e['type'] for e in events)))]
errors=[];warns=[]
def err(c,m):
 errors.append([c,m])
 if len(errors)<=30:print('ERROR',c,m,flush=True)
rules=rd(REL/'rules.jsonl');rule_by_id={r['rid']:r for r in rules}
meta=rd(REL/'metadata.jsonl');meta_by_id={}
for m in meta:
 if m['id'] in meta_by_id:err('meta','dup '+m['id'])
 meta_by_id[m['id']]=m
spl=rd(REL/'split.jsonl');split_by_key={x['key']:x for x in spl}
sources=rd(REL/'sources.jsonl');src_by_id={d['id']:d for d in sources}
rows={k:rd(REL/(k+'.jsonl')) for k in ['train','validation','holdout']}
print('loaded',{k:len(v) for k,v in rows.items()},'meta',len(meta),'split',len(spl),'rules',len(rules),flush=True)
ids={};stats={}
for k,rs in rows.items():
 seen=set();clean=0;diffc=Counter();runsc=Counter();typec=Counter();combc=Counter();levc=Counter();evc=Counter();lens=[];keyrows=defaultdict(list);keyclean=Counter();keywrong=Counter();ruleuse=Counter();wronguse=Counter();pos=Counter();adj=0
 for i,r in enumerate(rs,1):
  if set(r)!={'id','text_wrong','text_correct'}:err('schema',f'{k}:{i}')
  sid,w,c=r['id'],r['text_wrong'],r['text_correct']
  if not re.fullmatch(r'C[0-9a-f]{16}',sid):err('id',sid)
  if sid in ids:err('dup',sid)
  ids[sid]=k
  if sid not in meta_by_id:err('meta','missing '+sid);continue
  m=meta_by_id[sid]
  if m['split']!=k:err('meta','split '+sid)
  if m['key'] not in split_by_key:err('meta','key '+sid);continue
  sx=split_by_key[m['key']];keyrows[m['key']].append(sid)
  if sx['split']!=k:err('leak','key split '+sid)
  if len(w)!=len(c):err('len','unequal '+sid)
  if not 10<=len(c)<=80:err('len','range '+sid)
  if w!=w.strip() or c!=c.strip() or any(ch.isspace() for ch in w+c):err('char','ws '+sid)
  if not re.fullmatch('[一-龥，、；。？！]+',c):err('char','c '+sid)
  if not re.fullmatch('[一-龥，、；。？！]+',w):err('char','w '+sid)
  if [i for i,ch in enumerate(c) if ch in '，、；。？！']!=[i for i,ch in enumerate(w) if ch in '，、；。？！']:err('char','punct '+sid)
  if c!=sx['text'] or sha256(c.encode()).hexdigest()!=sx['hash'] or sha256(norm(c).encode()).hexdigest()!=sx['fingerprint'] or sx['key']!=sha256(c.encode()).hexdigest()[:16]:err('source',sid)
  lens.append(len(c));ev=m['events'];ds=[j for j in range(len(c)) if w[j]!=c[j]]
  if w==c:
   clean+=1;keyclean[m['key']]+=1
   if ev or m['diff'] or m['runs'] or m['combination']!='正确' or m['difficulty']!='正确' or m['event_count']!=0 or m['type_count']!=0:err('replay','clean '+sid)
  else:
   keywrong[m['key']]+=1
   if not 2<=len(ds)<=4:err('diff',sid)
   diffc[len(ds)]+=1;runs=sum(j-1 not in ds for j in ds);runsc[runs]+=1
   if runs<len(ev):adj+=1
   v=c;prev=-1
   for e in ev:
    a,b=e['start'],e['end'];co,wr=e['correct'],e['wrong']
    if a<prev or not(0<=a<b<=len(c)) or c[a:b]!=co or len(co)!=len(wr) or co==wr:err('replay',sid+' span')
    prev=b;r=rule_by_id.get(e['rule'])
    if not r or r['a']!=co or r['b']!=wr or r['k']!=e['type'] or e['type'] not in TYPES or not e.get('basis'):err('replay','rule '+sid)
    v=v[:a]+wr+v[b:];ruleuse[e['rule']]+=1;wronguse[wr]+=1
   if v!=w:err('forward',sid)
   u=w
   for e in ev:u=u[:e['start']]+e['correct']+u[e['end']:]
   if u!=c:err('inverse',sid)
   cov={p for e in ev for p in range(e['start'],e['end']) if c[p]!=w[p]}
   if cov!=set(ds) or sorted(m['diff'])!=ds or m['runs']!=runs or m['event_count']!=len(ev):err('replay',sid)
   tc=len(set(e['type'] for e in ev));typec.update(e['type'] for e in ev)
   if m['type_count']!=tc or m['combination']!=combo_of(ev) or m['difficulty']!=level({e['type'] for e in ev},ds):err('replay',sid+' labels')
   combc[m['combination']]+=1;levc[m['difficulty']]+=1;evc[len(ev)]+=1
   for p in ds:pos[p//10*10]+=1
   if m['combination']=='重复' and (len(ev)!=2 or ev[0]['rule']!=ev[1]['rule']):err('replay','重复 '+sid)
 for key,sids in keyrows.items():
  if k in ('train','validation'):
   if keywrong[key]>2:err('usage','wrong>2 '+key)
   if keyclean[key]>1:err('usage','clean>1 '+key)
  elif len(sids)!=1:err('usage','holdout rows '+key)
 stats[k]=dict(rows=len(rs),wrong=len(rs)-clean,clean=clean,orig=len(keyrows),len_mean=round(statistics.mean(lens),2),len_median=statistics.median(lens),len_min=min(lens),len_max=max(lens),len_bins={f'{10+10*i}-{19+10*i}':sum(1 for x in lens if 10+10*i<=x<=19+10*i) for i in range(7)},diff={str(x):diffc[x] for x in [2,3,4]},diff_pct={str(x):round(100*diffc[x]/max(1,sum(diffc.values())),2) for x in [2,3,4]},runs=dict(sorted(runsc.items())),events=dict(sorted(evc.items())),types={t:typec[t] for t in TYPES},type_pct={t:round(100*typec[t]/max(1,sum(typec.values())),2) for t in TYPES},combination={c:combc[c] for c in COMBOS},combination_pct={c:round(100*combc[c]/max(1,sum(combc.values())),2) for c in COMBOS},difficulty={d:levc[d] for d in DIFFS},difficulty_pct={d:round(100*levc[d]/max(1,sum(levc.values())),2) for d in DIFFS},adjacent_rows=adj,scene_orig={s:sum(1 for x in spl if x['split']==k and x['scene']==s) for s in SCENES},top_wrong_tokens=wronguse.most_common(20),distinct_wrong_tokens=len(wronguse),distinct_rules=len(ruleuse))
print('replay errors',len(errors),flush=True)
# 划分/来源/去重
if len(split_by_key)!=len(spl) or len({x['text'] for x in spl})!=len(spl):err('split','dup')
docs_by_split={k:{x['doc'] for x in spl if x['split']==k} for k in rows}
for a in rows:
 for b in rows:
  if a<b and docs_by_split[a]&docs_by_split[b]:err('leak','docs '+a+b)
grp_by_split={k:{x['group'] for x in spl if x['split']==k} for k in rows}
for a in rows:
 for b in rows:
  if a<b and grp_by_split[a]&grp_by_split[b]:err('leak','groups '+a+b)
site_counter=Counter();doc_orig=Counter();ok=0
for d in sources:
 f=HERE/d['file']
 if not f.exists():f=REL.parent/d['file']
 if not f.exists():f=Path(__file__).resolve().parent/d['file']
 if not f.exists():f=REL.parent/d['file']
 if not f.exists() or sha(f.read_bytes())!=d['sha256']:err('source',d['id'])
 else:ok+=1
 if not d.get('license'):err('lic',d['id'])
 site_counter[d['site']]+=1
for x in spl:
 g=[y for y in [x]][0]
 if x['doc'] not in src_by_id:err('source','doc '+x['doc'])
 doc_orig[x['doc']]+=1
# 集合交叉复用与重复文本
texts={k:{x['text_correct'] for x in rows[k]} for k in rows};wrongs={k:{x['text_wrong'] for x in rows[k] if x['text_wrong']!=x['text_correct']} for k in rows}
for k in rows:
 if len(texts[k])!=stats[k]['orig']:err('dup','correct '+k)
 wc=Counter(x['text_wrong'] for x in rows[k])
 if any(n>1 for n in wc.values()):err('dup','wrong '+k)
 if texts[k]&wrongs[k]:err('conflict',k)
for a in rows:
 for b in rows:
  if a<b and (texts[a]&texts[b] or texts[a]&wrongs[b] or wrongs[a]&texts[b] or wrongs[a]&wrongs[b]):err('leak',a+b)
# dev
dev=rd(R/'data/dev.jsonl');devn={}
for d in dev:devn[norm(d['text_correct'])]=1
for x in spl:
 if norm(x['text']) in devn:err('dev',x['key'])
# 近重复（C原句 vs dev；C错句 vs dev；跨集合原句）
dev_items=[(d['text_correct'],'d'+d['id']) for d in dev]+[(d['text_wrong'],'w'+d['id']) for d in dev]
def near(A,B,limit=74):
 G={}
 for t,i in B:G[i]=norm(t)
 res=[];winv=defaultdict(list)
 for t,j in B:
  y=norm(t)
  for g in set(y[k:k+3] for k in range(max(0,len(y)-2))):winv[g].append(j)
 for t,i in A:
  x=norm(t);gx=grams(x)
  if not gx:continue
  cands=Counter()
  for g in gx:
   for j in winv.get(g,()):cands[j]+=1
  for j,n in cands.items():
   if n<max(2,len(gx)//8):continue
   y=G[j]
   if abs(len(x)-len(y))>max(len(x),len(y))*0.5:continue
   r=ratio(x,y)
   if r>=limit:
    jc=jac(x,y)
    if r>=78 or jc>=0.48:res.append((round(r,1),round(jc,3),i,j))
 res.sort(reverse=True);return res
A=[(x['text'],x['key']) for x in spl]
res_dev=near(A,dev_items)
for z in res_dev[:10]:err('dev_near',str(z))
for a in range(3):
 for b in range(a+1,3):
  ks=list(rows)
  z=near([(x['text'],x['key']) for x in spl if x['split']==ks[a]],[(x['text'],x['key']) for x in spl if x['split']==ks[b]])
  for q in z[:5]:err('cross_near',str(q))
W=[(r['text_wrong'],r['id']) for k in rows for r in rows[k] if r['text_wrong']!=r['text_correct']]
z=near(W,dev_items)
for q in z[:10]:err('wrong_dev_near',str(q))
print('near dev',len(res_dev),'wrong-dev',len(z),flush=True)
print('sources ok',ok,'bad',len(sources)-ok,'scene',{k:v['scene_orig'] for k,v in stats.items()},flush=True)
out=dict(errors=errors,warns=warns,stats=stats,source_verified=ok,sources=len(sources),max_doc_share=[(d,round(100*n/len(spl),2)) for d,n in doc_orig.most_common(5)],site_share={s:round(100*n/len(spl),2) for s,n in site_counter.items()})
(REL/'final_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=1),'utf8')
print('TOTAL ERRORS',len(errors))
