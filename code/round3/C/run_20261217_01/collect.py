import requests,json,time,re,hashlib,datetime,concurrent.futures as cf,threading
from pathlib import Path
from urllib.parse import urljoin
from lxml import html
base='https://www.gov.cn/gongbao/'
root=Path('raw');root.mkdir(exist_ok=True)
tls=threading.local()
def load(url):
 if not hasattr(tls,'s'):tls.s=requests.Session()
 time.sleep(.65)
 r=tls.s.get(url,timeout=(6,15));r.raise_for_status()
 return r.content
def index(url):
 try:
  t=html.fromstring(load(url).decode('utf8'))
  out=[]
  for a in t.xpath('//a[contains(@href,"content_")]'):
   name=re.sub(r'\s+','',a.text_content())
   u=urljoin(url,a.get('href')).split('#')[0]
   if not u.startswith(base) or len(name)<6 or re.search('修改|废止|目录|批复|军事|军队|武器|公安|出口管制|军委|解读|习近平|…|增刊|条约|协定|任免|通报|答记者|新闻|讲话|报告|公报|代表团|发言|致辞|反恐|联合声明|联合公报|枪|弹药|爆炸|民兵|武装|国防|警察|刑事|安全审查',name):continue
   if re.search('办法|条例|规定|细则|规则|规范|方案|意见|规划|通告|通知|决定|纲要|行动计划|指引|规程|准则',name):out.append((u,name))
  return out
 except Exception as e:print('index',url,str(e)[:90]);return []
def fetch(d):
 url,name=d
 key=url.split('/')[-1].split('.')[0]
 dest=root/(key+'.html')
 if dest.exists():return
 try:
  b=load(url)
  doc=html.fromstring(b.decode())
  ps=doc.xpath('//*[@id="UCAP-CONTENT"]//p')
  if len(ps)<4:return
  dest.write_bytes(b)
  with open('downloads.jsonl','a',encoding='utf8') as f:
   f.write(json.dumps(dict(id=key,url=url,title=name,sha256=hashlib.sha256(b).hexdigest(),date=str(datetime.date.today())),ensure_ascii=False)+'\n')
 except Exception as e:print('skip',key,str(e)[:60])
if __name__=='__main__':
 issues=json.loads(load(base+'gbgl.json'))[0]['values']
 old={x['url'] for x in json.loads(Path('../../../round2/raw/catalog.json').read_text('utf8'))}
 with cf.ThreadPoolExecutor(3) as pool:
  for yr in ['2026年','2024年','2025年','2023年','2022年','2021年']:
   pages=[e['gname'] for e in issues[yr].values()]
   docs=dict(z for group in pool.map(index,pages) for z in group if z[0] not in old)
   print(yr,len(docs),list(docs.items())[:2],flush=True)
   list(pool.map(fetch,docs.items()))
   print('saved',len(list(root.glob('*.html'))),flush=True)
