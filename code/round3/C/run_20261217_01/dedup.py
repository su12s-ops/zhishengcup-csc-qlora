from extract import *
from rapidfuzz.fuzz import ratio
from collections import defaultdict
import unicodedata
cfg=json.loads(Path('config.json').read_text('utf8'))
def norm(t):return re.sub('[^一-龥a-z0-9]','',unicodedata.normalize('NFKC',t).lower())
def mask(t):
 return re.sub('市级以上|省级以上|县级以上|各级|[一二三四五六七八九十百千万]+|市场监督管理|行业主管|行政主管|主管|监督管理|行政管理|监督检查|监督工作|人民政府|管理部门|有关部门|相关部门|有关单位|生产经营单位|工作机构|经办机构|工作人员|从业人员|相关人员|申请人|当事人|经营者|保险公司|证券公司|金融机构|代理机构|评估机构|申请机构|服务机构|生产企业|管理机构|有关规定|相关规定|有关要求|法律法规|行政法规','@',t)
def grams(t):return {t[i:i+3] for i in range(len(t)-2)}
def score(a,b):
 A,B=grams(a),grams(b)
 return round(ratio(a,b),3),round(len(A&B)/len(A|B),4),round(ratio(mask(a),mask(b)),3)
def decision(s):
 t=cfg['near'];a,b,c=s
 if a>=t['ratio'] or b>=t['jaccard3'] or c>=t['masked']:return 'near'
 if a>=t['border'] or b>=.42 or c>=78:return 'border'
 return ''
def references():
 for p in ['data/dev.jsonl','data/holdout/holdout.jsonl','data/train/train.jsonl','data/validation/validation.jsonl','round2/B/holdout.jsonl','round2/B/train.jsonl','round2/B/validation.jsonl']:
  for a in read(R/p):
   for t in dict.fromkeys([a['text_correct'],a['text_wrong']]):yield p,a['id'],t
class Index:
 def __init__(self):
  self.index=defaultdict(list);self.data=[];self.exact={}
 def add(self,d,k,t):
  x=norm(t)
  for g in sorted(grams(x)):self.index[g].append(len(self.data))
  self.exact[x]=(d,k);self.data.append((d,k,x,mask(x)))
 def hits(self,t):
  x=norm(t);m=mask(x);G=grams(x)
  if x in self.exact:
   yield *self.exact[x],(100,1,100),'exact';return
  hits=Counter(j for g in sorted(G) for j in self.index.get(g,()))
  for j,n in hits.items():
   if n<max(1,len(G)//10):continue
   d,k,y,v=self.data[j]
   if max(ratio(x,y,score_cutoff=74),ratio(m,v,score_cutoff=78)) or n>=.42*len(G):
    s=score(x,y);why=decision(s)
    if why:yield d,k,s,why
if __name__=='__main__':
 test=[('申请人应当如实填写登记表，并对提交材料的真实性负责。','申请人应当如实填写登记表并对提交材料的真实性负责。'),('管理机构应当定期检查设备运行情况并做好记录。','服务机构应当定期检查设备运行情况并做好记录。'),('医生提醒患者按时服药并定期到医院复查。','老师提醒学生按时交作业并定期整理自己的笔记。'),('学校应当及时向学生家长通报调查结果。','学校应当及时向全体教师公布调查结果。')]
 for x,y in test:
  s=score(norm(x),norm(y));print(x,y,s,decision(s) or 'distinct')
