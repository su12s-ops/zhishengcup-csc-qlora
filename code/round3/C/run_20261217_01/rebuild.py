"""Run from the version directory. Reconstruct into a new directory without touching old outputs."""
from extract import *
import os,shutil,subprocess,datetime
HERE=Path(__file__).resolve().parent
def rebuild(out):
 out=out.resolve();out.mkdir(parents=True,exist_ok=False)
 sys.path.append(str(HERE.parent/'packages'));os.chdir(out)
 for name in ['config.json','extra.txt','extra2.txt','prior_lexicon.txt','wiki_allowed.jsonl','downloads.jsonl']:
  shutil.copyfile(HERE/name,name)
 import extract
 from approve import approved
 write('rules.jsonl',list(approved()))
 def verify(name):
  a=sha(Path(name).read_bytes());b=sha((HERE/name).read_bytes())
  print(name, a, 'OK' if a==b else 'MISMATCH',flush=True)
  if a!=b:raise ValueError(name)
 verify('rules.jsonl')
 docs=[];pool=[]
 os.chdir(HERE)
 for d,ps in extract.documents():
  a=list(extract.candidates(d,ps))
  if a:docs.append(d);pool.extend(a)
 os.chdir(out)
 write('documents.jsonl',docs);write('pool.jsonl',pool)
 verify('documents.jsonl');verify('pool.jsonl')
 import prepare
 prepare.main()
 verify('grouped.jsonl');verify('quarantine.jsonl')
 import generate
 generate.main('pilot',10)
 check_pilot(out/'pilot')
 generate.main('.',1)
 for k in ['split','sources','metadata','train','validation','holdout']:verify(k+'.jsonl')
 assert {x['key'] for x in read('pilot/split.jsonl')}<={x['key'] for x in read('split.jsonl')}
 return out
def check_pilot(p):
 ids=set();orig=read(p/'split.jsonl');meta={x['id']:x for x in read(p/'metadata.jsonl')}
 assert len({x['text'] for x in orig})==len(orig)==1000
 for k,n,c in [('train',1400,200),('validation',150,30),('holdout',100,20)]:
  A=read(p/(k+'.jsonl'));assert len(A)==n and sum(r['text_wrong']==r['text_correct'] for r in A)==c
  for r in A:
   i=r['id'];x=r['text_wrong'];y=r['text_correct'];assert i not in ids and 10<=len(y)==len(x)<=80;ids.add(i)
   d=[j for j,(a,b) in enumerate(zip(x,y)) if a!=b]
   assert len(d) in (0,2,3,4) and d==meta[i]['diff']
   for e in meta[i]['events']:
    l,h=e['start'],e['end'];assert x[l:h]==e['wrong'] and y[l:h]==e['correct']
    x=x[:l]+e['correct']+x[h:]
   assert x==y
 assert ids==set(meta)
 print('PASS pilot 1000 originals 1650 rows',flush=True)
if __name__=='__main__':
 dest=HERE/'replays'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
 print(dest,flush=True);rebuild(dest)
 if (HERE/'release.py').exists():
  for script in ['release.py','verify.py','sft_check.py','review.py','seal.py']:
   subprocess.run([sys.executable,'-B',str(HERE/script),str(dest)],check=True,cwd=HERE)
