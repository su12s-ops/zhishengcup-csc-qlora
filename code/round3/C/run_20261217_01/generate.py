from dedup import *
from itertools import combinations
import random,statistics
allowed={x['key'] for x in read("wiki_allowed.jsonl")}
rr=read('rules.jsonl')
REAL={'word','ime','initial'}
def bucket(t):return max(0,(len(t)-11)//10)
def h(s):return int(sha((str(cfg['seed'])+s).encode())[:14],16)
def groups(pool):
 docs=defaultdict(list);splits=defaultdict(list)
 for x in pool:docs[x['group']].append(x)
 totals=Counter();sc=Counter();ns=Counter()
 for d in sorted(docs,key=lambda d:(-len(docs[d]),h(d))):
  scene=Counter(x['scene'] for x in docs[d]).most_common(1)[0][0]
  origin=d[:4]
  def cost(k):
   size=cfg['target'][k][0]
   return (.75*totals[k]+.15*sc[k,scene]+.10*ns[k,origin])/size
  k=min(cfg['target'],key=cost);ls=docs[d];totals[k]+=len(ls);sc[k,scene]+=len(ls);ns[k,origin]+=len(ls);splits[k]+=ls
 return splits
def select(ls,n):
 used=Counter();seen=Counter();bins=Counter();chosen=[];queues=defaultdict(list)
 for x in ls:
  if x['key'] in ban or x['doc'] in ban:continue
  if x['doc'].startswith('wikinews') and not re.search('介绍结束后，演出|美印双方已就贸易|德拉尔创造的成绩|餐厅正式|日方已通过外交渠道',x['text']):continue
  if x['doc'].startswith('wikipedia') and x['key'] not in allowed:continue
  if x['text'].encode('gb2312','ignore').decode('gb2312')!=x['text']:continue
  queues[x['scene'],bucket(x['text'])].append(x)
 def priority(x):
  t=x['text'];v=len(set(i for i,z in x['h']))
  return (x['doc'].startswith('content'),v<2,not any(rr[z]['k']=='word' for i,z in x['h']),v<3,h(x['key']))
 for q in queues.values():q.sort(key=priority,reverse=True)
 while len(chosen)<n and queues:
  def cost(pair):
   s,b=pair
   return ((bins[b]+.5)/(cfg['lengths'][b]*n/100))**4+((seen[s]+.1)/(cfg['scenes'][s]*n/100))**1.3
  key=min(queues,key=cost);q=queues[key];x=q.pop()
  if not q:del queues[key]
  if used[x['doc']]>=cfg['cap_doc']:continue
  used[x['doc']]+=1;seen[key[0]]+=1;bins[key[1]]+=1;chosen.append(x)
 return chosen
def combo(events):
 if not events:return '正确'
 if len(set(z for i,z in events))<len(events):return '重复'
 if len(events)==1:return '单词'
 return ['','同类','两类','多类'][min(3,len(set(rr[z]['k'] for i,z in events)))]
def choices(x):
 opts=defaultdict(list);t=x['text'];rng=random.Random(h(t));hs=x['h'][:]
 rng.shuffle(hs)
 hs=sorted(hs,key=lambda iz:(rr[iz[1]]['k']!='word',iz[0]))[:18]
 for n in range(1,4):
  for es in combinations(hs,n):
   if any(i+len(rr[z]['a'])>j for (i,z),(j,_) in zip(es,es[1:])):continue
   diff=sum(rr[z]['d'] for i,z in es)
   if not 2<=diff<=4 or diff*7>len(t):continue
   c=combo(es);k=(diff,c)
   if c=='重复' and (n!=2 or es[1][0]-es[0][0]<7):continue
   if len({rr[z]['a'] for i,z in es})<n and c!='重复':continue
   if sum(rr[z]['k'] in ('ime','initial') for i,z in es)>1:continue
   if n==4:continue
   if len(opts[k])<24:opts[k].append(es)
   elif rng.random()<.06:opts[k][rng.randrange(24)]=es
 return opts
BASIS={'word':'限定搭配或语义角色','ime':'整词无调拼音相同，均为候选词','near':'前后鼻音、平翘舌或声母混淆','homophone':'字音声调相同','shape':'字形表近形部件','initial':'双拼音首字母序列相同'}
def level(types,ds):
 if not ds:return '正确'
 if len(types)>=3 and ds[-1]-ds[0]>=28:return '长距混合'
 if types<=REAL:return '语境实词'
 if types<= {'shape'} or types<= {'homophone'}:return '明显错字'
 return '一般音形'
def emit(x,es,k):
 t=x['text'];v=t;events=[]
 for start,z in es:
  r=rr[z];end=start+len(r['a']);assert t[start:end]==r['a']
  v=v[:start]+r['b']+v[end:]
  events.append(dict(start=start,end=end,correct=r['a'],wrong=r['b'],type=r['k'],rule=r['rid'],basis=BASIS[r['k']]))
 ds=[i for i in range(len(t)) if t[i]!=v[i]];types=set(e['type'] for e in events)
 lv=level(types,ds)
 sid='C'+sha((t+'\n'+v).encode())[:16]
 return dict(id=sid,text_wrong=v,text_correct=t),dict(id=sid,key=x['key'],split=k,events=events,diff=ds,runs=sum(i-1 not in ds for i in ds),event_count=len(es),type_count=len(types),combination=combo(es),difficulty=lv,basis={'正确':'原文保持','长距混合':'至少三机制且首尾差位跨度不小于28','语境实词':'全部错误均为成词的整词误选或词语混淆，须依靠上下文辨别','明显错字':'仅为同音或近形单字替换且错字不成词','一般音形':'其余单字音形混淆或音形与成词误选混合'}[lv])
def build(k,ls,scale):
 n,m,c=[i//scale for i in cfg['target'][k]]
 selected=select(ls,cfg['target'][k][0])[:n];assert len(selected)==n
 opts={x['key']:choices(x) for x in selected}
 clean=sorted(selected,key=lambda x:(bool(opts[x['key']]),not re.search('反映|化学反应|寻物启事|登录系统|权利|行使|必须|必需|合同|启示|发挥|采纳|制度|有效期|截止|截至|利益|意见|接受|据悉|知道|实验|表明|形成|记录|记载|经历|作用|调查|检查',x['text']),h('clean'+x['key'])))[:c]
 empty={x['key'] for x in selected if not opts[x['key']]}
 print('clean only',len(empty),k,flush=True)
 assert len(empty)<=c
 todo=[x for x in selected if x['key'] not in (empty if k!='holdout' else {x['key'] for x in clean})]
 repeat=sorted((x for x in todo if sum(map(len,opts[x['key']].values()))>=2),key=lambda x:(-min(len(opts[x['key']]),7),h('again'+x['key'])))
 todo+=repeat[:m-len(todo)];assert len(todo)==m
 todo.sort(key=lambda x:(len(opts[x['key']]),h('order'+x['key'])))
 rows=[emit(x,(),k) for x in clean];types=Counter();usage=Counter();combs=Counter();diffs=Counter();levels=Counter();used=defaultdict(list);pos=Counter()
 for it,x in enumerate(todo,1):
  key=x['key'];op=opts[key];prev=used[key]
  wopts={p:any(rr[z]['k']=='word' for es in op[p] for i,z in es) for p in op}
  def cost(p):
   d,co=p
   base=1.4*(diffs[d]+.2)/(it*cfg['diff'][d-2]/100)+(combs[co]+.2)/(it*cfg['combinations'][co]/100)
   if wopts[p]:
    wd=cfg['types']['word']-100*types['word']/max(1,types.total())
    base-=max(0,wd)*0.12
   return base
  def loss(es):
   score=0;total=types.total()+1
   for i,z in es:
    typ=rr[z]['k']
    score+=((types[typ]+.3)/(total*cfg['types'][typ]/100))**1.6+.8*usage[z]/(total/220+5)+.1*pos[i//10]/it
    if prev and any(i==j or z==w for j,w in prev):score+=2
   lv=emit(x,es,k)[1]['difficulty']
   score+=1.1*((levels[lv]+.3)/(total*cfg['difficulty'][lv]/100))**1.4
   return score
  for p in sorted(op,key=cost):
   possible=[es for es in op[p] if es!=prev]
   if possible:break
  es=min(possible,key=loss);used[key]=es
  if __import__('os').environ.get('GEN_DBG') and k=='train' and it<=25:print('DBG',it,p,len(possible),sum(1 for e in possible if any(rr[z]['k']=='word' for i,z in e)),[rr[z]['k'] for i,z in es],round(loss(es),3),round(loss(possible[0]),3),flush=True)
  for i,z in es:types[rr[z]['k']]+=1;usage[z]+=1;pos[i//10]+=1
  lv=emit(x,es,k)[1]['difficulty'];levels[lv]+=1
  combs[p[1]]+=1;diffs[p[0]]+=1;rows.append(emit(x,es,k))
 random.Random(h(k)).shuffle(rows)
 print(k,len(rows),len(selected),round(statistics.mean(len(x['text']) for x in selected),2),combs,diffs,types,levels,flush=True)
 return rows,[dict({a:b for a,b in x.items() if a!='h'},split=k) for x in selected]
def main(out,scale=1):
 out=Path(out);out.mkdir(exist_ok=True);pool=read('grouped.jsonl');meta=[];orig=[];splits=groups(pool)
 for k in cfg['target']:
  rows,xs=build(k,splits[k],scale);orig+=xs;meta.extend(m for r,m in rows)
  write(out/(k+'.jsonl'),[r for r,m in rows])
 write(out/'metadata.jsonl',meta);write(out/'split.jsonl',orig)
 docs=set(x['doc'] for x in orig);write(out/'sources.jsonl',[d for d in read('documents.jsonl') if d['id'] in docs])
ban=set(Path('exclude.txt').read_text('utf8').split()) if Path('exclude.txt').exists() else set()
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
