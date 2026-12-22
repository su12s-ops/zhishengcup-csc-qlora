import psutil
pinned=psutil.Process()
pinned.cpu_affinity(pinned.cpu_affinity()[-4:])
from pathlib import Path
from lxml import html
from hashlib import sha256
from collections import Counter
import re,json,sys
R=Path(__file__).resolve().parents[3]
def write(p,ds):
 with open(p,'w',encoding='utf8',newline='\n') as f:
  for d in ds:f.write(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n')
def read(p):return [json.loads(x) for x in Path(p).read_text('utf-8-sig').splitlines() if x]
def sha(b):return sha256(b).hexdigest()
def documents():
 for d in sorted(read('downloads.jsonl'),key=lambda x:x['id']):
  if not re.search('国务院|委员会|银行|总局|总署|部令|办公厅|关于|国家|中央|海关|管理局|人民政府|办公室|证监会|最高|税务局',d['title']) or re.search('协会|学会|联合会|商会|集团|总公司|声明|党内|党的|中共中央|纪检|宗教|赌博|恐怖|毒品|司法鉴定|核设施|民用航空器国籍|反洗钱',d['title']):continue
  d.update(site='国务院公报',license='中华人民共和国著作权法第五条第一项，国家机关行政性质文件正文',file='raw/'+d['id']+'.html')
  b=Path(d['file']).read_bytes();assert sha(b)==d['sha256']
  doc=html.fromstring(b.decode())
  ps=[p.text_content() if not p.xpath('ancestor::table') else '' for p in doc.xpath('//*[@id="UCAP-CONTENT"]//p')]
  yield d,ps
 for p in sorted(Path('raw').glob('wiki*.json')):
  b=p.read_bytes();d=json.loads(b);ps=d.pop('paragraphs')
  if d['site']=='wikinews' and not any('美印双方已就贸易' in v or '介绍结束后，演出' in v or '德拉尔创造的成绩' in v or '日方已通过外交渠道' in v for v in ps):continue
  if re.search('维基|报纸|头条|侵犯|谋杀|爆炸|受害|伤人|警察|武器|武装|军事|战争|战斗|地震灾情|恐袭|毒品|特朗普',d['title']):continue
  d.update(sha256=sha(b),file=p.as_posix())
  yield d,ps
 for p in sorted(Path('original').glob('*.txt')):
  b=p.read_bytes();yield dict(id=p.stem,file=p.as_posix(),title=p.stem,site='本次原创',date='2026-12-17',license='当前执行AI为本任务直接撰写，可随本任务使用和交付，非人工原稿',domain=p.stem.rstrip('0123456789'),sha256=sha(b)),b.decode('utf-8-sig').splitlines()
topics=[('教育教学','学生|教师|教学|学校|课程|教育|教材|老师|师资|高校|大学|幼儿园|学位|学科|办学|实习|招生|校园|职业培训|毕业生|中小学|学员|考试'),
('医疗健康','医疗|医院|医师|康复|健康|卫生|医生|护理|药品|医药|疫苗|疾控|患者|疾病|中医|临床|诊疗|医保|药物|养老|生育|药店|护士|体检|食品安全'),
('历史文化','博物馆|遗产|文化|历史|考古|文物|古迹|古树|古籍|图书馆|美术馆|传统村落|文学|非遗|艺术|戏曲|曲艺|音乐|出版|影视'),
('科学技术','科技|技术|创新|研究开发|科研|研发|数据|平台建设|科学|信息化|数字化|智能|云计算|算法|工程师|网络|互联网|软件|生物|实验室|电子|设备|监测|遥感|节能|再生能源|光伏|自动化|信息系统|通信|电力|环境保护|生态环境|污染物|机器人|气象|水文'),
('企业办公','企业|公司|员工|职工|用人单位|董事|股东|经理|办公|档案|供应商|生产经营|生产单位|经营者|经营主体|内部控制|内部管理|劳动合同|从业人员|客户|会议|人力资源|工作人员|工作岗位|合同管理'),
('经济金融','金融|经济|货币|债券|保险|贷款|收入|证券|银行|期货|财务|会计|会计师|股票|上市|股权|基金|资本|投资|外汇|税收|纳税|支付|资金|财政|价格|预算|信贷|资产|审计|交易|贸易|融资|债务|结算|跨境|出口|进出口|补贴|消费'),
('法律法规','法律|法规|规章|司法|执法|诉讼|法院|违法|行政处罚|责任追究|法定|依法|合同|权利|义务|仲裁|公证|行政许可|行政复议|举证|承担.*责任')]
def topic(t):
 for key,pat in topics:
  if re.search(pat,t):return key
 return '政务公文'
bad=re.compile(r'本[办法条例规定细章节法公告决定通知意见方案指南指引次部门地区级单位机构行政辖项市省局人公司年度文件区域类标准制度程序目录规划]|第[一二三四五六七八九十百]+[条款章节项]|前[款项述者条]|后者|下列|如[上下]|其他情形|另有|情形之一|之日起|年月日|日起施行|中华人民共和国|习近平|中央军委|军队|枪|弹药|武器|爆炸|自杀|核武|毒品|军工|国防|战斗|传染源|病毒|病原|细菌|军用|军事|国家秘密|党中央|政治局|党的|党组织|国务院令|附件|附表|附录|详见|以下[条件内容方面几情要求]|按照.*第|依照.*第|以下简称|不得有|概不|原文|参考文献|编辑|页面|翻译|条目|维基|来源于|需要引用|链接|参见|点击|广告|版权|网址|邮箱|联系人|联系电话|身份证|姓名|地址|电话号码|详细住址|开户行|[零一二三四五六七八九十百千万]+[年月日个次条款项级]|其中|上述|以上规定|这[一种个些项种里样类位是场些就也使就]|该[法项部门企业机构单位公司条例系统国市校文地区地人次项目书种类组织产品省年病时期]|如下|等的。|的，依|和其他有关规定执行|另行规定|另行制定|有[关]规定[办执进处]|相关规定[办执进处]|[、，]{2}|^([但然故又且在而对和或并则以由有等的其此该所从为除]\s*[，、]|这|那|他|她|它|你|我|其|已|并|即|又|或|且|与此|所[称述列需]|自|此|该|如前|若|另|于是|因此|但是|为此|所有这些|不仅|尽管如此|根据上述|其他|上述|同样|例如|比如|一是|二是|三是|一方面|同时|或者|以及|此外|接着|继而|但|而|再|其中|还有|也|目前，|其中的|当时|有的|后来|因而|随后|包括|不包括|具体|其中包括|相关的|被|仅|这里|前|否则|现将|特此|至于|相反|另外|有条件的|各地|所谓|关于|以上|以下|从而|现予|现就|特别是|并且|第一|第二|第三|最后|首先|其余|除|现印发|按照规定|属于|其中之一|鼓励有条件的|比如说|这种|当然|因为|主要包括|主要是|也有|尤其是|实际上|相对而言|由于此|换言之|可见|不仅如此|为了贯彻|为贯彻|认真贯彻|所[有需]的|据悉|对此|据此|对此事|通过上述|根据此|换句话说|因此而|又称|又名|也称|不再|当中|有些人|更重要的是|事实上|直到|至此|另一个|总体而言|一旦发现上述|就此|关于此|反之|至今|与此同时|由此|其次|进一步的|有关事项|由此可见|再者|综上|如有|请各|经研究|经国务院|经批准|受此|反过来|新修订)|[的和及与或由为在对及将、，]。$')
def candidates(d,ps):
 for i,p in enumerate(ps,1):
  orig=d['site']=='本次原创'
  if not orig and re.search('下列|如下|之一的|[:：]|（[一二三四五六七八九十]+）|【|附件|附表|〔|隐私政策|第.{0,4}章|转发|引自|转载|摘自|新华社|据报道|《|》|版权|本条所称',p):continue
  t=re.sub('^第[一二三四五六七八九十百零]+条','',p.strip()).strip()
  for j,v in enumerate(re.split('(?<=[。？！])',t),1):
   v=v.strip()
   if not 10<=len(v)<=80 or not re.fullmatch('[一-龥，、；]+[。？！]',v):continue
   if not orig and (re.search('^[一二三四五六七八九十百]+、|^(是|有下|凡|及|即使|为此|其余)|^[一二三四五六七八九十]+是|不得有|后，方可|应具备|的的|必需品|前项|该|本条|夸克|[甲乙丙]方|本着|本类|上述|前两|各省|小组办公室|下述|规定的期限内|所在地有关|其余|此后|其中|同时符合|参照执行|当事人应当|予以撤销。|死亡|死刑|枪|爆破|核酸|传染性|军事|案件|军队|侦查|公安|恐怖|警务|警察|电话|联系地址|纳入.*名录的。|应当[：。]|应当按照规定执行|等情形。|按照.*规定办理。|予以公布。$|。{2}',v) or bad.search(v) or v.count('、')>4 or v.count('；')>0 or re.search('^(应当|可以|不得|应|可|须|需|必要时|原则上|对前|未按|经查|对于|有权|一律|没有|有以下|可能|需要|根据|因上述|依照|已经|有上述)|应当具备|有关规定。|按规定。|之一。|其他.*的。|[，、][一-龥]。|.{0,5}。$' if len(v)<=12 else '^(应当|可以|不得|应|可|须|需|必要时|原则上|对前|未按|经查|对于|有权|一律|没有|有以下|可能|需要|根据|因上述|依照|已经|有上述)|应当具备|有关规定。|按规定。|之一。|其他.*的。|[，、][一-龥]。',v)):continue
   if not orig and d['site']=='国务院公报' and not re.search('应当|可以|不得|负责|有权|应[向在对将按]|必须|要[加强建推严充及确完落将组不结做依明抓把进制]|依法|负责|承担|鼓励|支持|建立|组织开展|完善|主要是|实行|适用于|是指|是.*的|包括|有义务|应当由|禁止|须经|应由|应当按照|享有|应符合|有责任',v):continue
   if not orig and d['site']!='国务院公报' and (len(v)<18 or re.search('于.*表示|称，|说，|告诉|指出，|报道，|引述|当局|去年|今天|昨日|近日|昨天|日前|据称|曾说|声称|声援|透露|证实|传媒|消息人士|专家说|当地|总理|主席|市长|校长|总统|议员|首相|宣布，|表示，|强调，|回应，|博士|教授|先生|小姐|女士|官员|球员|运动员|艺人|事发|案件|受访|臺|為|國|著名人物|所言|之一。',v)):continue
   yield dict(text=v,doc=d['id'],p=i,s=j,scene=d.get('domain') or topic(v))
if __name__=='__main__':
 docs=[];pool=[]
 for d,ps in documents():
  a=list(candidates(d,ps))
  if a:docs.append(d);pool.extend(a)
 write('documents.jsonl',docs);write('pool.jsonl',pool)
 print(len(docs),len(pool),Counter(x['scene'] for x in pool),Counter(x['doc'][:4] for x in pool))
 import random
 for x in random.Random(385).sample(pool,min(18,len(pool))):print(x['text'])
