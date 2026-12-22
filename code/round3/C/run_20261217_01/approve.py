from rules import *
bad=set("""水瓶 重典 按召 报诰 保户 须要 审察 调察 发声 告之 独力 规画 制做 制订计画 充份 反映 反应 自燃 历死 四项 四场 四故 四间 四实 自理 搜集 盆友 经藏 资料资鸟 保脏 经险 设位 评介 统二 合回 涉乃 用尸 制席 内谷 研穴 克制困难 履行义务 提出建议 降低成本 减轻负担 给予支持 给予奖励 加强管理 加强监督 符合要求 符合条件 符合规定 符合国家 符合相关 符合有关 符合法律 享有权利 合法权益 开展监测 开展业务 开展活动 提供保障 管理部门 有效期 运行情况 依法作出 予以处罚 提交材料 保障权益 维护权益 维护合法权益 配合调查 吸取教训 做出贡献 遵守规定 提高效率 保护环境 对外公布 依法取得 符合标准 相应的 建立制度 依法承担 进行评估 进行审查 进行调查 签订合同 签订协议 完善制度 独立承担 履行合同 审核适合 检查坚持 发展负责 生产市场 技术建设 服务访问 资料质量 记录交流 提供推广 业务义务 保护变化 方式发生 发现方向 环境合计 维护文化 结果价格 企业区域 机构警告 交易教育 服务范围""".split())
goodime=set('衣物 惯例 出力 为止 知道 精英 深情 事实 礼仪 人物 英勇 建言 橡木 烟酒 房市 欣喜 知性 证物 制服 自愿 举杯 接过 引航 带宽 奉献 公映 体型 战士 誓言 油管 夜雾 书局 啼叫 文体 写意 舍利 神迹 激化 利己 沿革 竞技 珍视 异议 元音 问话 诗兴 射击 争鸣 残余 晚膳 枝叶 回忆 城里 视线 串通 客机 墓地 逝世 技艺 昨夜'.split())
# 本轮（2026-12-17）逐对复核新增的词表：extra2.txt 中的词对直接进入批准集，不经过旧版过滤规则。
EXTRA2={x for line in Path("extra2.txt").read_text("utf8").splitlines() if line.strip() for x in line.split()[1:]}
REJECT2=set('建立健全>建立健壮 报送材料>报销材料'.split())
def approved():
 for r in make():
  a,b,k=r['a'],r['b'],r['k'];pair=a+'>'+b
  if pair in REJECT2:continue
  if pair in EXTRA2:yield r;continue
  if a+b in bad or b in bad or (k=='word' and a in bad and not b.startswith('符和')):continue
  if k=='ime' and b not in goodime:continue
  if k=='initial' and a+b not in '负责房租 设计手机 评估苹果 贷款打卡 办理比例 审核生活 农村内存 法律分类 说明生命 管理公路 部门报名 设备上班 项目姓名 问题委托 历史老师 文化晚会 社会时候 培训排序 标准备注 申请事情 系统相同 建立经历 合同话题 规定观点 申请社区 行为新闻 组织作者 技术结束 建设介绍':continue
  if b in '油管 计画 主管部位 具体其体 根据实在 报名 公开公升 对像 资鸟 时侯 制做 资廖 负折 符和要求 烟酒 矗立 死亡 管拟 规画 同音 合做 主药 课唐 归零 制昨 评价评介 性质 同义 形城':continue
  if b in '四实 烟酒房市 问蹄 资料资鸟 经艳 机厂 资鸟 欣喜重典 时间 欣喜烟酒 处拟 保付':continue
  yield r
if __name__=='__main__':
 a=list(approved());print(Counter(x['k'] for x in a));write('rules.jsonl',a)
