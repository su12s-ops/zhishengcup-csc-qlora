from generate import *
import shutil
HERE=Path(__file__).resolve().parent
base=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
dest=base/'release';dest.mkdir(exist_ok=True)
import prepare
def risk(t,e):
 a,b,i=e['correct'],e['wrong'],e['start']
 if b in '宏扬 举行评审 举行论证 举行验收 开办培训 开办服务 严厉执法 严厉管理 防治事故 举行公示 家俱 承受任务 承受责任 举行鉴定 承受赔偿责任'.split():return '另有可能成立的搭配或异形词'
 for phrase,q in [('情况说明','生命'),('管理部门','公路'),('审核档案','生活'),('重要权责','重药'),('统计设计','同级'),('重要事项','重药'),('重要情况','重药'),('办理结算','比例'),('行使权利','形式')]:
  if b==q and phrase in t:return '上下文可能另解 '+phrase
 if b=='公路' and re.search('交通|公路|道路|车辆|路网',t):return '道路语境'
 if b=='同级' and t[i+2:i+4] in ['机构','部门','单位']:return '层级歧义'
 if b=='经验' and t[i+2:i+4] in ['交流','分享','工作','总结']:return '经验搭配可通'
 if b=='现金' and re.search('资金|投资|交易|资产|支付|结算',t):return '金融语境'
 if b=='中药' and re.search('药|医院|医师|医疗|中医',t):return '医药语境'
 if b=='事件' and t[i+2:i+4] in ['管理','信息','记录','安排','统计']:return '事件搭配可通'
 return ''
def build():
 grouped={x['key']:x for x in read(base/'grouped.jsonl')}
 orig=read(base/'split.jsonl');meta=read(base/'metadata.jsonl');src=read(base/'sources.jsonl')
 news=iter(Path('news_replacements.txt').read_text('utf8').splitlines())
 joins={};newdocs=[]
 for x in orig:
  if not x['doc'].startswith('wikinews'):continue
  v=next(news);doc='Cnews'+str(len(newdocs)+1);path=Path('supplement',doc+'.txt')
  assert not path.exists() or path.read_text('utf8').strip()==v
  path.parent.mkdir(exist_ok=True)
  if not path.exists():path.write_text(v+'\n','utf8',newline='\n')
  d=dict(file=path.as_posix(),site='本次原创',title='新闻体模拟短稿'+doc,id=doc,date='2026-12-17',license='当前执行AI为本任务直接撰写，可随本任务使用和交付，非人工原稿',domain='新闻报道',sha256=sha(path.read_bytes()))
  newdocs.append(d)
  ky=x['key'];hval=sha(v.encode());hits,protect=prepare.candidates(v)
  x.update(text=v,doc=doc,p=1,s=1,key=hval[:16],hash=hval,fingerprint=sha(norm(v).encode()),group=doc,protected=protect)
  grouped[x['key']]=dict(x,h=hits);joins[ky]=x['key']
 src=[d for d in src if d['site']!='wikinews']+newdocs
 mapping={x['key']:x for x in orig}
 ids={m['id']:m for m in meta};used=set(ids);changes=[];records=[]
 extra=set(Path('extra_review_exclude.txt').read_text('utf8').split()) if Path('extra_review_exclude.txt').exists() else set()
 for k in cfg['target']:
  rows=read(base/(k+'.jsonl'))
  for i,r in enumerate(rows):
   m=ids[r['id']];ky=m['key'];reason=next((risk(r['text_correct'],e) for e in m['events'] if risk(r['text_correct'],e)),'')
   if ky in joins:reason='移除转载或署名、专名风险，使用独立新闻体模拟原稿'
   if r['id'] in extra:reason='补审存在另解'
   if reason:
    x=grouped[joins.get(ky,ky)];assert mapping[x['key']]['split']==k
    opts=choices(x);poss=[]
    for p,sets in opts.items():
     for es in sets:
      a,b=emit(x,es,k)
      if a['id'] in used or any(risk(x['text'],e) for e in b['events']):continue
      rank=(sum(e['type'] in ['word','ime','initial'] for e in b['events']),abs(p[0]-len(m['diff'])),p[1]!=m['combination'],h(a['id']))
      poss.append((rank,a,b))
    if not poss and x['text'].startswith('监察员应当坚持严格执法'):
     z=len(rr);rr.append(dict(a='执法',b='职法',rid=sha('执法>职法'.encode())[:12],k='homophone',d=1,py=[['zhi2','fa3'],['zhi2','fa3']]))
     a,b=emit(x,[(x['text'].index('执法'),z),(x['text'].rindex('执法'),z)],k)
     poss.append(((0,),a,b))
    assert poss,(r,reason)
    _,a,b=min(poss,key=lambda z:z[0]);used.add(a['id'])
    changes.append(dict(old_id=r['id'],id=a['id'],reason=reason,old_key=ky,key=b['key'],split=k))
    rows[i]=a;m=b
   records.append(m)
  write(dest/(k+'.jsonl'),rows)
 write(dest/'rules.jsonl',rr);write(dest/'metadata.jsonl',records);write(dest/'sources.jsonl',src);write(dest/'split.jsonl',orig);write(dest/'repairs.jsonl',changes)
 print('repairs',len(changes),Counter(c['reason'] for c in changes))
if __name__=='__main__':build()
