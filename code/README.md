# 智胜杯中文纠错 · QLoRA 交接

**先看 D4。** 按验证集选出的候选是 `adapters/D4_step192`，公开 dev 命中 61/300（20.33%）。固定末步 `adapters/D4_step288` 也命中 61 句，两者权重不同。后续训练从官方基座新建 LoRA。交接版不自动续跑、不自动提交比赛。

**截至 2026-12-18 本机核查时，第 10 次 D6 已启动，仍在训练。** 实际为 1,630 行、1,165 个独立正确原句、3 轮、612 步。旧设想 1,152 句 × 2 轮未按该规格执行。原任务说明中还残留 288 等旧步数，以冻结训练参数、实际输入和运行日志为准。这里仅收录输入和配置，不收录其运行中产物。原机结束后，先核对完成状态、权重摘要、原版评测及逐条预测，再决定是否更新候选。第 11 号留给下一次新训练。

## 从克隆到预检

面向 Windows 11 x64、PowerShell 5.1、Python 3.11 x64、单张 NVIDIA GPU。先装 Git、Python 3.11（带 py 启动器或放入 PATH，也支持 uv）及支持 PyTorch CUDA 12.6 的显卡驱动。需要 nvidia-smi、curl.exe、Windows GPU 性能计数器。以下命令在 PowerShell 运行。已有本地工作树时跳过克隆，在仓库根目录运行。

```powershell
$repo = Read-Host '输入有权限的私有仓库 HTTPS 地址'
git clone -- $repo zhishengcup-csc-qlora
Set-Location -LiteralPath .\zhishengcup-csc-qlora
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup.ps1
$py = '.\.venv-gpu\Scripts\python.exe'
& $py -X utf8 -B project.py smoke
.\check_env.ps1
```

setup 建立独立环境，先从 PyTorch 官方源安装 cu126 版 torch，再安装 requirements.txt 并执行 pip check。网络失败可重跑。smoke 仅使用两条自编测试句，测试配置、泄漏拒绝和临时归档 11/12，不占正式编号。未安装依赖时也可用任意本机 Python 3.11 运行 `python -X utf8 -B project.py smoke`。check_env 会报告 GPU 已占用情况，空闲后再启动正式任务。

### 先区分 Git 文件与授权资源

Git 保存工程代码、配置、重建索引、汇总指标、SHA-256 清单和测试样例。**本机已有、克隆不含**的数据、词表、来源记录、官方工具与三套适配器均由 `configs/resources.json` 列出相对路径及哈希。私有仓库本身不授予再分发许可。不要把整个本机目录打包、强制加入 Git 或把原始语料发给外部 AI。

1. 从组委会领取同版新手包，将原版 `qlora_eval/eval_qlora.py` 和 `qlora_eval/requirements.txt` 放到同名位置，根目录 dev.jsonl 放到 `data/dev.jsonl`。两份 PDF 放在根目录供查阅。评测脚本摘要应以 f5ace58e 开头，dev 以 58bb48c7 开头。版本不同先向组委会核对，切勿自行替换清单。
2. 队内负责人逐项确认授权后，在受控渠道按清单相对路径提供允许交付的文件，接收方将这些文件放在一个资源根目录。以下导入仅复制清单中的匹配文件，跳过来源缺失项，拒绝覆盖冲突。完整核验仅适用于已获全部资源的情况。**只有 Git 时不能真实复现历史训练或推理。**
3. 历史重建的最小输入是 `data/versions/c2_1_1/train.jsonl`、`data/versions/b_v2_0/train.jsonl`。也可直接取对应 `data/train/d*_train.jsonl` 跳过重建。训练另需 `data/validation/c211_validation.jsonl`、`data/holdout/c211_holdout.jsonl`、官方 dev、评测脚本及基座。历史推理只需对应评测集、官方脚本、基座和目标适配器目录中的 adapter_config.json 与 adapter_model.safetensors。原始适配器配置保留历史基座位置字段以保持哈希，运行时显式加载当前目录基座，不从旧字段取文件。
4. 无权取得历史样本时按下文自建三个新分区。无权取得历史适配器时只能自行训练，无法承诺重现原权重或成绩。没有官方 dev 和脚本时只做离线检查。

```powershell
$resources = Read-Host '输入已授权资源根目录'
& $py -X utf8 -B project.py import --source "$resources"
.\build_data.ps1
& $py -X utf8 -B project.py verify
.\train.ps1 --config configs/D4.json --dry-run
.\evaluate.ps1 --adapter adapters/D4_step192 --split validation --dry-run
```

本机已备齐清单时略过 import。build_data 根据冻结的两池行号和序列化方式重新生成训练文件，检查每个输出的完整 SHA-256，已有一致文件直接保留。dry-run 不需要模型权重。verify 不验证另行下载的基座。

## 模型和运行

唯一基座为 [Qwen/Qwen3-1.7B-Base](https://modelscope.cn/models/Qwen/Qwen3-1.7B-Base)。执行下列命令，下载器对照 ModelScope 元信息和官方评测脚本内的文件大小、SHA-256 逐文件检查，支持 .part 续传。放置位置为 `local_gpu/models/Qwen3-1.7B-Base`。下载异常检查网络、剩余空间和缓存的 local_gpu/logs/repo.json。源版本变化或已存在文件损坏时先隔离旧文件再核查，不能跳过摘要验证。

```powershell
.\download_model.ps1
.\check_env.ps1
.\train.ps1 --config configs/D4.json --execute
```

**train 和 evaluate 默认预检，只有 --execute 才会实际运行。** 先选定实验再执行。历史 D1–D6 用 configs/D1.json 至 D6.json。以下分别给出新训练末步和历史候选的评测命令。先看 validation，冻结选择规则再确认 holdout 和 dev。

```powershell
$run = Get-ChildItem .\local_gpu\experiments -Directory | Sort-Object CreationTime -Descending | Select-Object -First 1
.\evaluate.ps1 --adapter (Join-Path $run.FullName 'adapter') --split validation --execute
.\evaluate.ps1 --adapter adapters/D4_step192 --split dev --execute
Get-ChildItem .\local_gpu\evaluations -Recurse -Filter metrics.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | Get-Content -Encoding UTF8
```

- 训练按北京时间和序号在 local_gpu/experiments 归档，保存 train.jsonl、train_config.json、training_log.jsonl、gpu.jsonl、status.json、training_summary.json、adapter 及 checkpoints/epoch_N。新评测写入 local_gpu/evaluations 下独立目录，查看命令输出的路径、metrics.json 和 predictions.jsonl。异常先看 guard_stdout.log、worker_console.log 或 console.log。保留失败记录。
- 在同机同目录用原配置恢复最近完整轮末断点。只信任自己生成的恢复文件，校验状态、配置、数据和摘要。不要加载外部 .pt。以下命令仅适用于中断的 D4。已完成时拒绝恢复。主动重做同一配置使用 --restart 新编号。不同克隆不共享计数器，并行协作先约定编号。
```powershell
$failed = Read-Host '输入中断归档的完整路径'
.\train.ps1 --config configs/D4.json --resume "$failed" --execute
```

### GPU 与官方约束

- 输入为 10–80 字当代书面汉语，正确句原样返回，错句仅改错误位置，目标每句 2–4 处，保留长度、标点及空格。不要将公开 dev、历史验证或留出样本加入训练，禁止直接拿公开现成数据集训练。私测整句 EM 占 50%，数据工作 20%，答辩 30%，同分关注正确句误改率。最终以组委会原文和最新通知为准。
- 仅做 4-bit NF4 双重量化基座上的 QLoRA SFT。禁全参、全精度 LoRA、合并提交、RAG 和纯提示方案。官方脚本热加载适配器，单句单次贪心生成，do_sample=False、num_beams=1，上限 min(2 × 输入长度, 200)，只做官方 strip，逐字符完全匹配。不得加入重排、二次生成或修补输出。训练提示词直接引用官方 PROMPT，正文为“纠正下句中的错别字或词语，只输出纠正后的句子，若原句正确则输出原句：”后换行接输入。
- configs/qlora.json 沿用 4070 历史配置，q/k/v/o_proj，r=8、alpha=16、dropout=0.05，AdamW、学习率 1e-4、batch=1、累积 8、长度 256、seed 20261216。prompt 与 padding 标签为 -100，目标末尾监督 EOS，拒绝截断。FP16 autocast + GradScaler、非重入梯度检查点、裁剪 1.0、5% 预热后余弦衰减，尾组按实际大小归一化。当前正式入口支持 3 或 6 轮，这是工程校验，可经研究和测试后扩展。
- 训练和推理均受 8 GB 上限约束。按设备 0 整卡总量 T（MiB）取 min(7200,T−768)，启动前占用必须低于 min(3200,保护线−4000)。4070 Laptop 8188 MiB 对应 7200/3200，6144 MiB 对应 5376/1376。--low 改用 min(6800,T−1024)，降低分配上限，留出更多余量，不改变模型、训练方法或官方解码。两类命令都支持该参数，如 `.\train.ps1 --config configs/D4.json --low --dry-run`。先关掉其他 GPU 工作负载。遇到 OOM、监测失败或超限先停止核查，勿提高保护线。
- GPU 进程由独立守护程序约每 200 ms 采样 nvidia-smi 和 WDDM 进程专用显存，结合 PyTorch 分配限制及峰值记录。离散采样不能证明瞬时峰值。4070 已有历史实训，迁移版未重训，3060 Laptop 6GB 和其他显卡未实测。无 WDDM 计数器或非 Windows 环境需要另行适配。

## 数据工程与扩充

| 位置 | 用途 |
|---|---|
| src、configs/generation.json | 第一轮清洗、音形关系、生成及独立审计。v1.0 训练/验证/留出为 502/56/48 行 |
| round2、round2/cloud_v2 | 公报采集、B 构造、规则校验，复用 SFT 编码和适配器校验。B v2.0 为 1255/197/159 行，含同原句不同注错版本 |
| round3/C、C2、C2_1、C2_1_1 | 第三轮原型、多来源抽取、生成保护、复核和发布。C2 共 1000 句，C2.1 部分发布 600/72/73，C2.1.1 从 C2 原件和复核台账重新判定，467/61/62 |
| data/versions、data/provenance | 历史池、元数据、来源登记、许可记录。C2.1.1 的评测分区单独放在 data/validation 和 data/holdout |
| local_gpu/formal | data_audit 筛选、pairing 匹配、trainer 训练、archive 编号、cli 调度、gpu_guard 和 worker 隔离执行 |
| project.py、configs | 统一入口、硬件策略调用、数据版本、资源和历史指标摘要 |

从合法原文保留 URL、修订号、抓取时间、授权证据、文档哈希、段落和句号索引。抽取时清理标记、空白和条号，筛长度、字符、繁简、重复及敏感片段。按文档分组后分区，禁止同一句不同错版跨区。用原文和错文两侧比对 ID、原样文本和 NFKC 归一文本。历史门禁还筛原文相似度 ≥78、模板遮罩后 ≥82 或字符三元组 Jaccard ≥0.48 的近重复，排除共用文档与可疑专名。GB2312 一级字等是自定保守筛选条件。部分自编语料无文章级来源键，dev 无文档元数据，仍需人工复核近似泄漏。

**六类错误**在 round2/rules.py、round2/pairs.txt、round3/C2 和 C2_1 的 05_generators.py、05_generators_data 下维护。同音字核对带调读音，近音按声韵混淆替换，形近字查形近对，输入法误选使用同拼音整词，词语搭配看上下文限定的混淆对，首字母相同要求完整拼音有别。06_protection.py 和 c211_protection.py 保护人地机构、数字、单位等跨度。拒绝重叠、改出另一种合理表述、修改专名或无法唯一纠正的候选。记录事件跨度、主类型及辅助特征，分别统计事件数与不同字符数，词级错误二者可能不同。人工盲审和授权签字不能由程序通过代替。

**版本关系**。统一审计后 C2.1.1 剩 464 条，B 剩 1,166 行、701 条独立原句。按长度、错点与 token 预算等分层做最大流配对，D1 取 C 侧 381，D2 取 B 侧 381。D3 每对取一侧（C 191 + B 190），381 条独立原句中 68 正确、313 含错。D4 合用两侧，762 条独立原句中 136 正确、626 含错。D5 与 D3 的 train 文件完全相同，轮数加倍。D6 用全合格池，1,630 行中有 270 行正确，独立原句 1,165。configs/indices.json 以 C 池后接 B 池为零基索引，保存历史行序。D1、D2 和 D6 使用紧凑 JSON，D6 保留 CRLF。

本机完整资源下可独立导出并核验 C2.1.1，再重算历史合格池与 D1/D2。最后一条需要官方分词器，先下载模型。每次写入新目录。

```powershell
$c = '.\round3\C2_1_1\run_20261217_fix01'
$work = Join-Path 'scratch' ([guid]::NewGuid().ToString('N'))
& $py -X utf8 -B "$c\18_quality_gate.py" --release "$work\release"
& $py -X utf8 -B "$c\19_verify_release.py" --release "$work\release" --report "$work\verify.json"
& $py -X utf8 -B "$c\20_duplicate_check.py" --release "$work\release" --report "$work\duplicates.json" --run-id review
& $py -X utf8 -B local_gpu/formal/data_audit.py --work "$work\audit"
& $py -X utf8 -B local_gpu/formal/pairing.py --work "$work\audit" --out "$work\pairs"
```

### 新建数据版本

在独立工作目录尝试生成器变更，保留来源和复核台账。早期脚本使用各轮原有的中间文件、工作目录和人工决策，部分会写固定输出，不能顺序盲跑。只保存了关键快照和复核输入，缺少全量候选、历史环境及部分中间件时无法从网络逐字还原全部历史流程。历史重建用上方的冻结输入，新增数据按下列方式发布。

1. 新建 data/custom/D7，放入已复核的 train.jsonl、validation.jsonl、holdout.jsonl。每行 UTF-8 JSON 只含三个非空字符串，格式见 tests/sample.jsonl，测试句不参与训练。用稳定且唯一的 id，text_wrong 为输入，text_correct 为唯一答案。保持独立验证和留出。如需与历史直接比较，沿用原验证及留出文件内容。
2. 先按上面方法排查同文档、近重复、错点、歧义和许可。以下入口检查格式、长度、重复对、跨区 ID 和文本泄漏并固定摘要，不代替语义复核。必须取得原版 dev。新增配置默认 3 轮，需要 6 轮时在正式运行前改新配置 epochs。每版新建目录，不覆盖旧配置。
3. 在根目录运行。新版本的评测同样传 --config data/custom/D7/D7.json，dev 始终固定。要更换数据池或超参数，先调整对应的校验和实验设计，保留对照。

```powershell
.\build_data.ps1 --source data/custom/D7
.\train.ps1 --config data/custom/D7/D7.json --dry-run
```

## 公开 dev 复核

逐条按 id 对齐 300 条原始预测和官方答案，重算 exact_matches 并与 metrics.json 对照。configs/results.json 留存分区指标及证据哈希。非等长列是预测与参考长度不同的句数。旧预测和日志留在原实验档案。仅 5 条正确句，FPR 为零不能证明真实误改风险很低。

| 次序 / 模型 | 数据与训练预算 | dev 命中 | EM | 非等长 |
|---|---|---:|---:|---:|
| 裸基座 | 无微调 | 1 | 0.33% | 291 |
| 1 H1 | C2.1.1 × 1，59 步 | 43 | 14.33% | 98 |
| 2 E3 | C2.1.1 × 3，177 步 | 54 | 18.00% | 95 |
| 3 R2 | 换种子 20261218，3 轮中选第 2 轮 118 步，事后按原规则恢复补评 | 54 | 18.00% | 95 |
| 4 D1 | 381 × 3，144 步 | 49 | 16.33% | 99 |
| 5 D2 | 381 × 3，144 步 | 43 | 14.33% | 97 |
| 7 D3 | 381 × 3，144 步 | 45 | 15.00% | 103 |
| 8 D4 候选 | 762 × 2，192 步 | 61 | 20.33% | 102 |
| 8 D4 末步 | 762 × 3，288 步 | 61 | 20.33% | 100 |
| 9 D5 | 381 × 6，288 步 | 52 | 17.33% | 108 |

第 6 次为失败的 D3 运行，保留编号。第 10 次无已确认终分。D4 step-96、192、288 验证分别 20、21、20 / 61。192 与 288 的 holdout 都是 31/62，dev 字级 F1 分别为 43.73% 和 44.36%。192 按验证规则入选，仅差一条，不能据此断言稳定优于末步。D5 step-288 验证 22/61、留出 29/62，验证 NLL 在第 2 轮约 0.162 后回升至第 6 轮约 0.202，重复训练出现过拟合迹象。D4、D5 同为 288 步，语料覆盖与重复度一起变化，因果结论有限。

## 权限与研究交接

- v1 和 B 自编部分查 source_register_v1.csv、b_sources.csv 及原始记录，包含 AI 编写和待核条目。国务院公报仅取符合条件的行政文件正文，逐文核对文种、出处、附载作品及网站条款，不把整站作为自由素材。
- C 系列按 data/provenance/c211_sources.csv 和 c211_licence_evidence.json 追溯。中文维基百科、教科书、导游、学院记录为 CC BY-SA 4.0，维基新闻记录为 CC BY 4.0。逐修订核查[维基条款](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)，保留作者或贡献者历史、固定链接、许可、改动说明并满足相同方式共享条件。
- [Python 文档](https://docs.python.org/3/license.html)核查 PSF 许可、版权声明、译文和第三方例外。[MDN](https://developer.mozilla.org/en-US/docs/MDN/Writing_guidelines/Attrib_copyright_license)记录为 CC BY-SA 2.5+，逐页核对版本、作者、来源、改动及相同方式共享。[WHO](https://www.who.int/about/policies/publishing/copyright)部分出版物为 CC BY-NC-SA 3.0 IGO，逐条确认适用范围、非商业、署名、改编说明及额外授权。记录不等于已取得传播权。
- [基座模型卡](https://huggingface.co/Qwen/Qwen3-1.7B-Base)标注 Apache-2.0。分发涉及原许可、适用 NOTICE、版权和修改声明等要求。赛务材料及衍生权重的队内转交范围仍须确认。三套适配器保留原字节，逐项对过各轮 metrics 中两文件的 SHA-256。权重摘要开头依次为 D4 192 ed5a0018、D4 288 f0b3f256、D5 288 c79ef25f。Git 不含基座、权重、恢复状态、受限原文、官方包或私有日志。
- 下一步先复核 D6，区分独立原句数、重复率、总步数和监督 token 数。优先扩充有明确上下文的独立语料、真实输入法误选和语义搭配，增加干净句与最小对照组，单独统计误改、漏改、非等长和跨域表现。历史留出和公开 dev 已反复观察，另建未触碰的盲测集。训练端研究长度保持，评测端不改官方解码。
- 错误位置加权只做过 CPU 可行性研究。D4 的 1,658 个差异字符可映射到 1,476 个监督 token，占 6.37%。严格对齐筛选排除了大量非等长难例，证据不足以归因于复制倾向。可设计独立消融，尚无该方案的 GPU 收益结论。
- 交给 Codex 或 DSH 时可直接说“先读 README 和 configs/results.json，运行 smoke 与 dry-run，确认资源授权和第 10 次状态。给出单变量实验、冻结选择规则和失败判据。未经我同意不启动训练、不上传资源、不提交比赛。” 历史判断允许修订，保留证据并明确区分计划与实测。
