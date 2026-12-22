from pathlib import Path
import requests,time,hashlib,json,re,datetime,random
from lxml import html
from urllib.parse import quote
s=requests.Session()
s.headers.update({'User-Agent':'ChineseSpellingResearch/1.0 (local academic study; Python requests)'})
def get(site,title):
 time.sleep(2)
 url='https://zh.'+site+'.org/zh-cn/'+quote(title.replace(' ','_'),safe='/:')
 r=s.get(url,timeout=(6,15));r.raise_for_status()
 return html.fromstring(r.content.decode()),r.content,url
subjects={
'历史文化':'故宫 长城 中华文化 中国建筑 中国园林 中国陶瓷 中国画 中国书法 中国戏曲 京剧 昆曲 皮影戏 中国民间艺术 敦煌 莫高窟 颐和园 圆明园 北京中轴线 苏州古典园林 丝绸之路 中国茶文化 茶叶 中国饮食文化 春节 清明节 元宵节 端午节 中秋节 传统节日 博物馆 文物保护 世界遗产 非物质文化遗产 考古学 甲骨文 汉字 简化字 印刷术 造纸术 图书馆 中国历史 中国文学 小说 中国电影 戏剧 油画 动画电影 纪录片 图书出版 中国古代科学技术 文化遗产 艺术史 民俗学 摄影 中国音乐 民族音乐 围棋 乐器 中国铁路发展史 城墙 青铜器 陶器 陶瓷 文物 建筑史',
'教育教学':'教育 学习 教学 义务教育 课程 教育学 学前教育 高等教育 职业教育 特殊教育 远程教育 终身学习 基础教育 教师 幼儿园 小学 中学 大学 图书馆学 科普 阅读 写作 语言教育 教育心理学 学习理论 数学教育 科学教育 实验室 教科书 外语教学 在线学习 家庭教育 电子学习 教学方法 课堂 التعليم 高考 中华人民共和国教育 教育技术学 心理学 认知心理学 记忆 创造力 学习障碍 教育改革',
'科学技术':'科学 技术 可再生能源 计算机 互联网 人工智能 机器学习 深度学习 自然语言处理 汉语拼音 中文输入法 网络安全 数据库 程序设计 软件工程 数字图像处理 视频压缩 信息技术 机器人 遥感 地理信息系统 通信技术 光纤 半导体 太阳能 光伏发电 风力发电 水力发电 核能 电池 锂离子电池 天文望远镜 太空望远镜 航天器 人造卫星 行星 月球 地球 太阳系 太阳 日食 银河系 天文学 气候变化 气象学 台风 雷暴 地震 火山 地质学 水循环 海洋 河流 森林 湿地 生态系统 珊瑚礁 生物多样性 光合作用 环境保护 空气污染 水污染 塑料 回收利用 垃圾分类 高速铁路 桥梁 隧道 建筑工程 电动汽车 自动驾驶汽车 交通运输 城市轨道交通',
'医疗健康':'医疗 卫生 健康 公共卫生 医院 护理学 急救 健康饮食 营养学 食品安全 运动 睡眠 肥胖症 高血压 糖尿病 心血管疾病 心脏病 中风 骨质疏松症 癌症 近视 视力 听力 牙齿 龋齿 疫苗 流感 普通感冒 洗手 传染病 免疫系统 过敏 心理健康 压力 抑郁症 焦虑症 老龄化 康复医学 吸烟 空气质量 职业病 呼吸系统 消化系统 医学 视网膜 眼镜 眼睛 耳朵 皮肤 口腔卫生 食物中毒 维生素 蛋白质 运动医学 慢性病 医疗保险',
'经济金融':'经济学 市场经济 宏观经济学 供给和需求 经济增长 通货膨胀 货币政策 中央银行 银行 金融 金融市场 证券市场 股票 债券 保险 期货 基金 资本市场 风险管理 利率 汇率 国际贸易 电子商务 失业 国内生产总值 消费者物价指数 经济发展 货币 数字货币 投资 会计学 经济危机 产业结构 共享经济 规模经济',
'企业办公':'公司 企业 企业管理 管理学 市场营销 项目管理 人力资源管理 组织行为学 办公室 办公自动化 远程办公 电子邮件 电子签名 供应链管理 客户关系管理 质量管理 成本会计 财务管理 会计 审计 内部控制 管理信息系统 物流 商业模式 企业文化 团队合作 知识管理 财务报表 人力资源 战略管理 商标 品牌 生产管理 库存管理'}
def fetch(site,title,domain):
 try:
  t,b,url=get(site,title)
  foot=' '.join(t.xpath('//*[@id="footer-info-copyright"]//a/@href'))
  if 'by/4.0' not in foot and 'BY-SA_4.0' not in foot:return
  if '页面不存在' in title or re.search('侵犯版权|疑似侵权|著作权问题|涉嫌侵权|疑似拷贝|版权存疑|机器翻译|来自美国之音|来自自由亚洲|本文转载|公有领域的材料|本条目包含|本文包含来自|翻译自外文|本文引自|原创报道并非|本文全部或部分',t.text_content()):return
  rev=re.search('"wgRevisionId":([0-9]+)',b.decode())[1]
  key=site+rev
  dest=Path('raw',key+'.json')
  if dest.exists():return
  ps=[]
  for i,p in enumerate(t.xpath('//*[@id="mw-content-text"]//p[not(ancestor::table)]' if site=="wikinews" else '//*[@id="mw-content-text"]//div[contains(@class,"mw-parser-output")]/p')):
   for n in p.xpath('.//sup|.//style|.//script'):n.drop_tree()
   ps.append(p.text_content())
  if not ps:return
  data=dict(id=key,url=url,title=t.xpath('//h1')[0].text_content(),site=site,domain=domain,revision=rev,author='中文维基新闻贡献者' if site=='wikinews' else '中文维基百科贡献者',history='https://zh.'+site+'.org/w/index.php?oldid='+rev+'&action=history',permalink='https://zh.'+site+'.org/w/index.php?oldid='+rev,license='https://creativecommons.org/licenses/'+('by' if site=='wikinews' else 'by-sa')+'/4.0/',html_sha256=hashlib.sha256(b).hexdigest(),date=str(datetime.date.today()),paragraphs=ps)
  dest.write_text(json.dumps(data,ensure_ascii=False),'utf8')
 except Exception as e:print(str(e)[:85])
if __name__=='__main__':
 rnd=random.Random(128)
 wp=[('wikipedia',title,d) for d,l in subjects.items() for title in l.split() if re.fullmatch('[一-龥]+',title)];rnd.shuffle(wp)
 for y,m in [(2026,i) for i in range(4,0,-1)]+[(2025,i) for i in range(12,0,-1)]+[(2024,i) for i in range(12,6,-1)]:
  try:
   t,_,_=get('wikinews',f'Wikinews:{y}年/{m}月')
   news=list(dict.fromkeys(a for a in t.xpath('//*[@id="mw-content-text"]//a/@title') if not re.search('[:：]|头条|報紙|报纸|不存在|维基|軍|军|枪|弹|袭|武器|戰|战|俄|侵|恐|暴|炸|习近平|杀|刑|監|审|案件|大选|示威|特朗普|总统|选举|冲突|攻|香港|臺灣|台湾|朝鲜|以色列|加沙|病逝|死|逮捕|訪問|专访|警|乌克兰|遊行|囚|政治|判|犯罪|被捕|性侵|外交|拘|毒|刀|议员|火灾|联合国新闻',a) and len(a)>8))
   print(y,m,len(news),len(wp))
   for title in news[:45]:fetch('wikinews',title,'新闻报道')
  except Exception as e:print(str(e)[:80])
  for _ in range(0):fetch(*wp.pop())
