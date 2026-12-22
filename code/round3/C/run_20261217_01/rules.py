from extract import *
from pypinyin import lazy_pinyin,Style
from functools import lru_cache
@lru_cache(None)
def py(w):
 return tuple(lazy_pinyin(w,style=Style.TONE3,neutral_tone_with_five=True))
def plain(w):return [s.rstrip('12345') for s in py(w)]
def near(a,b):
 return any((x.replace(j,k)==y or y.replace(j,k)==x) for x,y in zip(plain(a),plain(b)) if x!=y for j,k in [('ng','n'),('sh','s'),('zh','z'),('ch','c'),('n','l'),('f','h')])
def curated():
 ex={}
 for line in Path('extra2.txt').read_text('utf8').splitlines():
  if not line.strip():continue
  k,*pairs=line.split()
  for pair in pairs:
   a,b=pair.split('>');ex[(a,b)]=k
 return ex
def make():
 seen=set();ex=curated()
 for f in ['prior_lexicon.txt','extra.txt','extra2.txt']:
  for line in Path(f).read_text('utf8').splitlines():
   if not line.strip():continue
   k,*pairs=line.split()
   for pair in pairs:
    a,b=pair.split('>')
    if a==b or (a,b) in seen or len(a)!=len(b):continue
    k=ex.get((a,b),k)
    dif=[i for i,(p,q) in enumerate(zip(a,b)) if p!=q]
    if k=='homophone' and (py(a)!=py(b) or len(dif)!=1):continue
    if k=='near' and (len(dif)!=1 or not near(a,b)):continue
    if k=='shape' and len(dif)!=1:continue
    if k=='ime' and (plain(a)!=plain(b) or len(dif)!=2):continue
    if k=='initial' and (len(dif)!=2 or [x[0] for x in plain(a)]!=[x[0] for x in plain(b)] or plain(a)==plain(b)):continue
    if k=='word' and (len(dif)>2 or len(a)<2 or (len(a)==2 and (a,b) not in ex)):continue
    seen.add((a,b))
    yield dict(k=k,a=a,b=b,d=len(dif),rid=sha(pair.encode())[:12],py=[py(a),py(b)])
if __name__=='__main__':
 pool=list(make())
 for k in ['homophone','near','ime','initial','shape','word']:print(k,' '.join(x['a']+x['b'] for x in pool if x['k']==k))
