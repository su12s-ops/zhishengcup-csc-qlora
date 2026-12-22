# 智胜杯参赛作品提交包

**队伍：______________　队长：______________**（提交前把本行和压缩包名补成真实队名、队长名）

## 目录结构

```
队名_队长名字/
├─ adapter/                 最终提交的 QLoRA 适配器（PEFT 热加载，不合并）
│   ├─ adapter_model.safetensors
│   └─ adapter_config.json
├─ data/                    原始语料与处理后数据
│   ├─ raw/                 自编八领域原句 + 六类锚点词对表 lexicon.txt
│   ├─ provenance/          来源登记、许可证据、来源清单 csv
│   ├─ versions/            v1_0 / b_v2_0 / c2_1_1 三套历史版本池 + metadata
│   ├─ train/               d1~d4、d6_train.jsonl（提交候选 D6 用的训练集）
│   ├─ custom/              D7A…D10 各轮自建版本（含 D10 最终扩充集与 events）
│   ├─ validation/          c211_validation.jsonl（61 句内部验证）
│   ├─ holdout/             c211_holdout.jsonl（62 句内部留出）
│   └─ dev.jsonl            组委会公开 dev（300 句，仅自测）
├─ code/                    完整训练/评测工程（原交接仓库，去掉 .venv-gpu 与本地大文件）
│   ├─ project.py           统一入口：train / evaluate / build_data / smoke / verify / check_env
│   ├─ setup.ps1 check_env.ps1 download_model.ps1 train.ps1 evaluate.ps1 build_data.ps1
│   ├─ 一键运行.ps1          一键流程（setup → smoke → check_env → download_model → evaluate）
│   ├─ 一键运行说明.md       规则 5.3 要求的一键脚本说明 + 复现口径 + 本机环境实况
│   ├─ configs/             qlora.json、D6.json、D10.json、resources.json（逐文件 SHA-256）等
│   ├─ qlora_eval/          组委会官方评测脚本（未改）与其依赖
│   ├─ local_gpu/formal/    带显存守护的训练器、调度与数据审计
│   ├─ data_pipeline_D10/   D10 扩充集生成/审计/新句语料三个脚本
│   ├─ round2/ round3/ src/ tests/   历史数据构造与审查代码
│   └─ data/                工程内数据副本（与上一级 data/ 一致，保证 project.py 能跑）
├─ report/                  技术报告 Word + PDF（各一份，PDF 共 5 页 ≤10 页）
├─ logs/                    训练日志、损失曲线、显存记录
│   ├─ D6/                  最终候选 D6：training_log.jsonl、gpu.jsonl、summary/status/各轮 metrics
│   ├─ D10/                 最后一次扩充实验 D10：同上
│   ├─ curves/              每组两张 PNG（loss + 显存）与导出的 CSV
│   └─ training_summary.csv 两组训练汇总对照
└─ README.md                本文件
```

## 最终候选（口径摘要）

- 适配器：**D6（第 11 次训练）Epoch 2**；权重 SHA-256 `741c00afeebe58d9f2332d5c059bd0fadf3da494448afdc81a58ef1c988b6c6c`，配置 `0422c6d09a08ac72c044bfa08f4b81c8a8369ae11afc48a2014c4282e761e403`。
- 内部验证 61 句：V=26（EM 42.62%），含错句整句命中 11/46，正确句误改 0/15，字级 F1 0.5736。
- 内部留出 62 句：29/62（EM 46.77%），字级 F1 0.5339。
- 官方 dev 300 句：65/300（EM 21.67%），FPR 0；一次性确认集 120 句：74/120（EM 61.67%，FPR 2.5%）。
- D10（第 20 次训练）扩充到 2944 行后，选中轮验证 V=27、留出 H=31，达 REVIEW；但一次性确认集已在第 17 次用尽，按事先冻结的规则保留 D6。详见 report/ 与 logs/。

## 提交前必须替换的两处占位符

1. 本文件第一行的队名、队长名；
2. 外层 zip 文件名：把 `队名_队长名字.zip` 改成 `真实队名_真实队长名.zip`；包内顶层目录同理。
