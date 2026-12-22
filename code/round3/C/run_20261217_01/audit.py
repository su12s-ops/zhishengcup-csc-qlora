# -*- coding: utf-8 -*-
"""独立审核：只读取最终导出文件、原始文件与规则表，重新计算全部统计与重放校验。"""
import psutil as _ps
try:_ps.Process().cpu_affinity(_ps.Process().cpu_affinity()[-4:])
except Exception:pass
import json,re,sys,statistics,unicodedata,importlib.util,hashlib,collections,math,platform
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
R=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
cfg=json.loads((HERE/'config.json').read_text('utf8'))
SCENES=list(cfg['scenes']);TYPES=list(cfg['types']);COMBOS=list(cfg['combinations']);DIFFS=cfg['difficulty'];LENB=[2,3,10,30,35,15,5]
def rd(p):return [json.loads(l) for l in Path(p).read_text('utf-8-sig').splitlines() if l.strip()]
def sha(b):return sha256(b).hexdigest()
def norm(t):return re.sub('[^一-龥a-z0-9]','',unicodedata.normalize('NFKC',t).lower())
def mask(t):
 return re.sub('市级以上|省级以上|县级以上|各级|[一二三四五六七八九十百千万]+|市场监督管理|行业主管|行政主管|主管|监督管理|行政管理|监督检查|监督工作|人民政府|管理部门|有关部门|相关部门|有关单位|生产经营单位|工作机构|经办机构|工作人员|从业人员|相关人员|申请人|当事人|经营者|保险公司|证券公司|金融机构|代理机构|评估机构|申请机构|服务机构|生产企业|管理机构|有关规定|相关规定|有关要求|法律法规|行政法规','@',t)
def grams(t):
 s=set()
 for i in range(len(t)-2):s.add(t[i:i+3])
 return s
from rapidfuzz.fuzz import ratio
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
PUNCT=set('，。、；：？！“”‘’（）《》〈〉【】—…·「」『』,.;:?!()[]{}<>-"/\\%#@&*+=_|~`$\'')
errors=[];warns=[];out={}
def err(cat,msg):
 errors.append([cat,msg])
 if len(errors)<=40:print('ERROR',cat,msg,flush=True)
def warn(cat,msg):
 warns.append([cat,msg])
# ---------- 读取 ----------
rules=rd(HERE/'rules.jsonl');rule_by_id={r['rid']:r for r in rules}
docs_all={d['id']:d for d in rd(HERE/'documents.jsonl')}
pool_texts={x['text'] for x in rd(HERE/'pool.jsonl')}
grouped={x['key']:x for x in rd(HERE/'grouped.jsonl')}
meta=rd(HERE/'metadata.jsonl');meta_by_id={}
for m in meta:
 if m['id'] in meta_by_id:err('meta','duplicate metadata id '+m['id'])
 meta_by_id[m['id']]=m
spl=rd(HERE/'split.jsonl');split_by_key={x['key']:x for x in spl}
sources=rd(HERE/'sources.jsonl');src_by_id={d['id']:d for d in sources}
rows={k:rd(HERE/(k+'.jsonl')) for k in ['train','validation','holdout']}
print('loaded rows',{k:len(v) for k,v in rows.items()},'meta',len(meta),'split',len(spl),flush=True)
# ---------- A 字段与ID ----------
ids={};clean={};stats={}
for k,rs in rows.items():
 seen=set();clean[k]=0;diffc=Counter();runsc=Counter();typec=Counter();combc=Counter();levc=Counter();evc=Counter();lens=[];pos=Counter();keyrows=defaultdict(list);keyclean=Counter();keywrong=Counter();per_scene=Counter();per_scene_rows=Counter();per_scene_clean=Counter();ruleuse=Counter();wronguse=Counter();adj=0;typepos=defaultdict(list)
 for i,r in enumerate(rs,1):
  if set(r.keys())!={'id','text_wrong','text_correct'}:err('schema',f'{k}:{i} keys {sorted(r.keys())}')
  sid,w,c=r.get('id'),r.get('text_wrong'),r.get('text_correct')
  if not all(isinstance(x,str) for x in (sid,w,c)):err('type',f'{k}:{i} non-str');continue
  if not sid or not re.fullmatch(r'C[0-9a-f]{16}',sid):err('id',f'{k}:{i} bad id {sid}')
  if sid in ids:err('id','duplicate id '+sid)
  ids[sid]=k
  if sid not in meta_by_id:err('meta','missing meta '+sid);continue
  m=meta_by_id[sid]
  if m['split']!=k:err('meta',f'split mismatch {sid}')
  if m['key'] not in split_by_key:err('meta',f'key missing {sid}');continue
  sx=split_by_key[m['key']]
  if sx['split']!=k:err('leak',f'key split mismatch {sid}')
  keyrows[m['key']].append(sid);per_scene[sx['scene']]+=1
  # 字符检查
  if len(w)!=len(c):err('len',f'unequal length {sid}')
  if not 10<=len(c)<=80:err('len',f'correct length {len(c)} {sid}')
  if w!=w.strip() or c!=c.strip() or any(ch.isspace() for ch in w+c):err('char',f'whitespace {sid}')
  if not re.fullmatch('[一-龥，、；。？！]+',c):err('char',f'bad char in correct {sid} '+str([(ch,hex(ord(ch))) for ch in c if not re.match('[一-龥，、；。？！]',ch)]))
  if not re.fullmatch('[一-龥，、；。？！]+',w):err('char',f'bad char in wrong {sid}')
  if [i for i,ch in enumerate(c) if ch in '，、；。？！']!=[i for i,ch in enumerate(w) if ch in '，、；。？！']:err('char',f'punctuation position changed {sid}')
  if len(set('，、；。？！'))!=len('，、；。？！'):pass
  if c!=sx['text']:err('source',f'text differs from split entry {sid}')
  if sha256(c.encode()).hexdigest()!=sx['hash']:err('source',f'hash mismatch {sid}')
  if sha256(norm(c).encode()).hexdigest()!=sx['fingerprint']:err('source',f'fingerprint mismatch {sid}')
  if sx['key']!=sha256(c.encode()).hexdigest()[:16]:err('source',f'key not sha prefix {sid}')
  lens.append(len(c))
  # 与分组池核对
  g=grouped.get(m['key'])
  if not g or g['text']!=c or g['doc']!=sx['doc'] or g['scene']!=sx['scene']:err('source',f'grouped mismatch {sid}')
  # 重放
  ev=m['events'];ds=[j for j in range(len(c)) if w[j]!=c[j]]
  if w==c:
   clean[k]+=1;keyclean[m['key']]+=1
   if ev or m['diff'] or m['runs'] or m['combination']!='正确' or m['difficulty']!='正确':err('replay',f'clean row has events {sid}')
   if m['event_count']!=0 or m['type_count']!=0:err('replay',f'clean counts {sid}')
  else:
   keywrong[m['key']]+=1
   if not 2<=len(ds)<=4:err('diff',f'diff chars {len(ds)} {sid}')
   diffc[len(ds)]+=1
   runs=sum(j-1 not in ds for j in ds);runsc[runs]+=1
   if runs<1:err('diff','zero runs')
   if runs<len(ev):adj+=1
   # 正向
   v=c;prev=-1
   for e in ev:
    a,b=e['start'],e['end'];co,wr=e['correct'],e['wrong']
    if not (isinstance(a,int) and isinstance(b,int) and 0<=a<b<=len(c)):err('replay',f'bad span {sid}')
    if a<prev:err('replay',f'overlap/unsorted {sid}')
    prev=b
    if c[a:b]!=co:err('replay',f'correct slice mismatch {sid} {co}')
    if len(co)!=len(wr) or b-a!=len(co):err('replay',f'len event {sid}')
    if co==wr:err('replay',f'noop event {sid}')
    r=rule_by_id.get(e['rule'])
    if not r or r['a']!=co or r['b']!=wr or r['k']!=e['type']:err('replay',f'rule mismatch {sid} {e}')
    if e['type'] not in TYPES:err('replay','bad type')
    if not e.get('basis'):err('replay','no basis')
    v=v[:a]+wr+v[b:]
    ruleuse[e['rule']]+=1;wronguse[wr]+=1
   if v!=w:err('replay',f'forward != wrong {sid}')
   # 逆向
   u=w
   for e in ev:u=u[:e['start']]+e['correct']+u[e['end']:]
   if u!=c:err('replay',f'inverse != correct {sid}')
   # 事件覆盖的差异位置并集
   cov=set()
   for e in ev:
    for p in range(e['start'],e['end']):
     if c[p]!=w[p]:cov.add(p)
   if cov!=set(ds):err('replay',f'diff positions != events {sid} {sorted(cov)} {ds}')
   if sorted(m['diff'])!=ds:err('replay',f'meta diff {sid}')
   if m['runs']!=runs:err('replay',f'runs {sid}')
   if m['event_count']!=len(ev):err('replay',f'event_count {sid}')
   tc=len(set(e['type'] for e in ev));typec.update(e['type'] for e in ev)
   if m['type_count']!=tc:err('replay',f'type_count {sid}')
   if m['combination']!=combo_of(ev):err('replay',f'combination {sid} {m["combination"]} {combo_of(ev)}')
   lv=level({e['type'] for e in ev},ds)
   if m['difficulty']!=lv:err('replay',f'difficulty {sid} {m["difficulty"]} {lv}')
   combc[m['combination']]+=1;levc[m['difficulty']]+=1;evc[len(ev)]+=1
   for p in ds:pos[p//10*10]+=1
   for e in ev:typepos[e['type']].append(e['start']/max(1,len(c)-1))
   if m['combination']=='重复':
    rr=[e['rule'] for e in ev]
    if len(rr)!=2 or rr[0]!=rr[1]:err('replay',f'repeat rule not twice {sid}')
   if m['combination']=='单词' and len(ev)!=1:err('replay','单词 len!=1')
   if m['combination']=='同类' and not(len(ev)>=2 and tc==1):err('replay','同类 invalid')
   if m['combination']=='两类' and tc!=2:err('replay','两类 invalid')
   if m['combination']=='多类' and tc<3:err('replay','多类 invalid')
 # 原句使用约束
 for key,sids in keyrows.items():
  if k in ('train','validation'):
   if keywrong[key]>2:err('usage',f'{k} key wrong rows {keywrong[key]} {key}')
   if keyclean[key]>1:err('usage',f'{k} key clean rows {keyclean[key]} {key}')
  else:
   if len(sids)!=1:err('usage',f'{k} key rows {len(sids)} {key}')
 stats[k]=dict(rows=len(rs),wrong=len(rs)-clean[k],clean=clean[k],orig=len(keyrows),len_mean=round(statistics.mean(lens),2),len_median=statistics.median(lens),len_min=min(lens),len_max=max(lens),len_bins={f'{10+10*i}-{19+10*i}':sum(1 for x in lens if 10+10*i<=x<=19+10*i) for i in range(7)},diff={str(x):diffc[x] for x in [2,3,4]},diff_pct={str(x):round(100*diffc[x]/max(1,sum(diffc.values())),2) for x in [2,3,4]},runs=dict(sorted(runsc.items())),events=dict(sorted(evc.items())),types={t:typec[t] for t in TYPES},type_pct={t:round(100*typec[t]/max(1,sum(typec.values())),2) for t in TYPES},combination={c:combc[c] for c in COMBOS},combination_pct={c:round(100*combc[c]/max(1,sum(combc.values())),2) for c in COMBOS},difficulty={d:levc[d] for d in DIFFS},difficulty_pct={d:round(100*levc[d]/max(1,sum(levc.values())),2) for d in DIFFS},adjacent_rows=adj,position_buckets=dict(sorted(pos.items())),scene_orig={s:sum(1 for x in spl if x['split']==k and x['scene']==s) for s in SCENES},top_wrong_tokens=wronguse.most_common(20),distinct_wrong_tokens=len(wronguse),distinct_rules=len(ruleuse),type_pos_mean={t:round(statistics.mean(v),3) for t,v in typepos.items()})
print('replay done errors',len(errors),flush=True)
# ---------- B 划分与来源 ----------
if len(split_by_key)!=len(spl):err('split','duplicate keys')
if len(set(x['text'] for x in spl))!=len(spl):err('split','duplicate original text')
docs_by_split={k:set(x['doc'] for x in spl if x['split']==k) for k in rows}
for a in docs_by_split:
 for b in docs_by_split:
  if a<b and docs_by_split[a]&docs_by_split[b]:err('leak',f'docs overlap {a} {b}: {list(docs_by_split[a]&docs_by_split[b])[:3]}')
grp_by_split={k:set(x['group'] for x in spl if x['split']==k) for k in rows}
for a in grp_by_split:
 for b in grp_by_split:
  if a<b and grp_by_split[a]&grp_by_split[b]:err('leak',f'groups overlap {a} {b}')
# 来源与哈希
src_ok=0;src_bad=0;site_counter=Counter();scene_site=Counter();missing_raw=[]
for d in sources:
 f=HERE/d['file']
 if not f.exists():err('source',f'missing raw {d["file"]}');missing_raw.append(d['id']);continue
 if sha(f.read_bytes())!=d['sha256']:err('source',f'sha mismatch {d["id"]}')
 else:src_ok+=1
 if not d.get('license'):err('source',f'no license {d["id"]}')
 site_counter[d['site']]+=1
for x in spl:
 g=grouped.get(x['key'])
 if not g or g['doc'] not in src_by_id:err('source',f'split doc missing in sources {x["key"]}')
 else:scene_site[(x['scene'],src_by_id[g['doc']]['site'])]+=1
# 单来源最高占比
site_orig=Counter(src_by_id[grouped[x['key']]['doc']]['site'] for x in spl if x['key'] in grouped and grouped[x['key']]['doc'] in src_by_id)
doc_orig=Counter(grouped[x['key']]['doc'] for x in spl if x['key'] in grouped)
print('sources verified',src_ok,'bad',src_bad,flush=True)
# ---------- C 重复与近重复 ----------
all_texts={k:{x['text_correct'] for x in rows[k]} for k in rows}
all_wrong={k:{x['text_wrong'] for x in rows[k] if x['text_wrong']!=x['text_correct']} for k in rows}
# 精确重复
for k in rows:
 c=Counter(x['text_correct'] for x in rows[k])
 if len(c)!=stats[k]['orig']:err('dup',f'{k} distinct correct != originals')
 wc=Counter(x['text_wrong'] for x in rows[k]);dw=[t for t,n in wc.items() if n>1]
 if dw:err('dup',f'{k} duplicate wrong inputs {len(dw)} {dw[:2]}')
 if all_texts[k]&all_wrong[k]:err('conflict',f'{k} wrong==correct {list(all_texts[k]&all_wrong[k])[:2]}')
for a in rows:
 for b in rows:
  if a<b:
   if all_texts[a]&all_texts[b]:err('leak',f'correct overlap {a} {b}')
   if all_texts[a]&all_wrong[b] or all_wrong[a]&all_texts[b]:err('leak',f'wrong/correct overlap {a} {b}')
   if all_wrong[a]&all_wrong[b]:err('leak',f'wrong overlap {a} {b}')
devp=R/'data/dev.jsonl';dev=rd(devp)
dev_texts={}
for d in dev:
 dev_texts[d['text_correct']]=('dev_correct',d['id']);dev_texts.setdefault(d['text_wrong'],('dev_wrong',d['id']))
dev_norm={norm(t):(k,i) for t,(k,i) in dev_texts.items()}
c_correct=[(x['text'],x['key'],x['split']) for x in spl]
c_wrong=[(r['text_wrong'],r['id'],meta_by_id[r['id']]['key'],k) for k in rows for r in rows[k] if r['text_wrong']!=r['text_correct']]
exact_dev=0
for t,key,sp in c_correct:
 if norm(t) in dev_norm:exact_dev+=1;err('dev',f'correct exact/norm overlap with dev {key}')
for t,i,key,sp in c_wrong:
 if norm(t) in dev_norm:exact_dev+=1;err('dev',f'wrong norm overlap with dev {i}')
# 近重复：C原句 vs dev、C原句跨集合、C错句 vs 其他原句、C错句 vs dev
def near_check(items_a,items_b,same_ok=None,label='',limit=74):
 """items: list of (text,id); use 3-gram inverted index to shortlist; returns list of (score,ratio,jac,mask,ida,idb)"""
 inv=defaultdict(set)
 for j,(t,jid) in enumerate(items_b):
  for g in grams(norm(t)):inv[g].add(j)
 res=[]
 for t,iid in items_a:
  x=norm(t);G=grams(x)
  if not G:continue
  cand=Counter()
  for g in G:
   for j in inv.get(g,()):cand[j]+=1
  for j,n in cand.items():
   if n<max(3,len(G)//6):continue
   t2,jid=items_b[j]
   if same_ok and same_ok(iid,jid):continue
   y=norm(t2)
   r=ratio(x,y);m=ratio(mask(x),mask(y));jc=jac(x,y)
   if r>=limit or m>=limit or jc>=0.42:res.append((round(r,1),round(jc,3),round(m,1),iid,jid))
 res.sort(reverse=True)
 return res
dev_items=[(t,str(i)+k) for t,(k,i) in dev_texts.items()]
res_dev_c=near_check([(t,key) for t,key,sp in c_correct],dev_items,label='dev')
high_dev=[x for x in res_dev_c if x[0]>=78 or x[2]>=82 or x[1]>=0.48]
for x in high_dev[:10]:err('dev_near',f'C original near dev {x}')
# 跨集合原句近重复
leak_near=[]
ks=list(rows)
for a in range(len(ks)):
 for b in range(a+1,len(ks)):
  A=[(x['text'],x['key']) for x in spl if x['split']==ks[a]];B=[(x['text'],x['key']) for x in spl if x['split']==ks[b]]
  rr=near_check(A,B,limit=74)
  for x in rr:
   if x[0]>=78 or x[2]>=82 or x[1]>=0.48:err('cross_near',f'{ks[a]}~{ks[b]} {x}')
   leak_near.append((ks[a],ks[b])+x)
# 错句 vs 其他原句（排除同一原句）
orig_items=[(x['text'],x['key']) for x in spl]
by_id={r['id']:r for k in rows for r in rows[k]}
wrong_near=[]
for t,i,key,sp in c_wrong:
 # shortlist via index
 pass
inv=defaultdict(set)
for j,(t,key) in enumerate(orig_items):
 for g in grams(norm(t)):inv[g].add(j)
conflict_wrong=0
for t,i,key,sp in c_wrong:
 x=norm(t);G=grams(x);cnt=Counter()
 for g in G:
  for j in inv.get(g,()):cnt[j]+=1
 for j,n in cnt.items():
  if n<max(3,len(G)//6):continue
  t2,key2=orig_items[j]
  if key2==key:continue
  y=norm(t2);r=ratio(x,y);m=ratio(mask(x),mask(y));jc=jac(x,y)
  if r>=78 or m>=82 or jc>=0.48:
   conflict_wrong+=1
   if conflict_wrong<=15:err('wrong_other_orig',f'{i} near other original {key2} r={r:.1f} m={m:.1f} j={jc:.2f}')
# 错句 vs dev 近重复
wrong_dev=near_check([(t,i) for t,i,key,sp in c_wrong],dev_items,limit=74)
high_wd=[x for x in wrong_dev if x[0]>=78 or x[2]>=82 or x[1]>=0.48]
for x in high_wd[:15]:err('wrong_dev_near',f'{x}')
print('near checks done',len(res_dev_c),len(leak_near),conflict_wrong,len(wrong_dev),flush=True)
# ---------- D dev 基准 ----------
lens=[len(d['text_wrong']) for d in dev];dd=[sum(a!=b for a,b in zip(d['text_wrong'],d['text_correct'])) for d in dev];rr=[sum(i-1 not in [j for j in range(len(d['text_wrong'])) if d['text_wrong'][j]!=d['text_correct'][j]] for i in [j for j in range(len(d['text_wrong'])) if d['text_wrong'][j]!=d['text_correct'][j]]) for d in dev]
devstat=dict(n=len(dev),len_mean=round(statistics.mean(lens),2),len_median=statistics.median(lens),len_min=min(lens),len_max=max(lens),diff={str(k):dd.count(k) for k in [0,2,3,4]},runs=dict(sorted(Counter(rr).items())))
if len(dev)!=300 or devstat['diff']!={'0':5,'2':120,'3':104,'4':71} or abs(devstat['len_mean']-49.13)>0.02:err('baseline',f'dev stats differ {devstat}')
# ---------- E 输出 ----------
out['errors']=errors;out['warns']=warns[:200];out['stats']=stats;out['dev']=devstat
out['sources']=dict(verified=src_ok,bad=src_bad,docs=len(sources),by_site=dict(site_counter),max_site_share=dict((s,round(100*n/len(spl),2)) for s,n in site_orig.items()),max_doc_share=doc_orig.most_common(5),max_doc_pct=round(100*doc_orig.most_common(1)[0][1]/len(spl),2) if doc_orig else None,scene_site={f'{a}|{b}':n for (a,b),n in scene_site.items()})
out['near']=dict(dev_c_short=len(res_dev_c),dev_c_high=len(high_dev),cross_short=len(leak_near),wrong_other_orig=conflict_wrong,wrong_dev_short=len(wrong_dev),wrong_dev_high=len(high_wd),examples_high_dev=high_dev[:10],examples_cross=[x for x in leak_near if x[2]>=78 or x[4]>=82 or x[3]>=0.48][:10],examples_wrong_dev=high_wd[:10])
out['constraints']=dict(all_ids_unique=len(ids)==sum(len(v) for v in rows.values()),meta_count=len(meta),split_count=len(spl),rule_count=len(rules))
(HERE/'audit_result.json').write_text(json.dumps(out,ensure_ascii=False,indent=1),'utf8')
print('ERRORS',len(errors),'WARNS',len(warns))
for e in errors[:30]:print(e)
