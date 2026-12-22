# 智胜杯参赛作品 · 一键运行
# 用法（在 code\ 目录）：
#   powershell -ExecutionPolicy Bypass -File .\一键运行.ps1
#   powershell -ExecutionPolicy Bypass -File .\一键运行.ps1 -Mode train
# 说明见 一键运行说明.md
param([ValidateSet('all','evaluate','train')][string]$Mode = 'all')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$adapter = Join-Path (Split-Path $PSScriptRoot -Parent) 'adapter'

Write-Host '[1/5] setup.ps1  — 建 .venv-gpu，装 torch==2.6.0+cu126 与 requirements.txt'
& .\setup.ps1
if ($LASTEXITCODE) { throw "setup failed $LASTEXITCODE" }

Write-Host '[2/5] smoke — 合成数据自检（配置、泄漏拒绝、归档编号），不占 GPU'
& .\.venv-gpu\Scripts\python.exe -X utf8 -B project.py smoke
if ($LASTEXITCODE) { throw "smoke failed $LASTEXITCODE" }

Write-Host '[3/5] check_env — Python / 依赖 / CUDA / GPU 显存自检'
& .\check_env.ps1
if ($LASTEXITCODE) { throw "check_env failed $LASTEXITCODE" }

Write-Host '[4/5] download_model — 从 ModelScope 下载 Qwen3-1.7B-Base 并逐文件校验 SHA-256'
& .\download_model.ps1
if ($LASTEXITCODE) { throw "download_model failed $LASTEXITCODE" }

if ($Mode -eq 'train') {
    Write-Host '[5/5] train — 按提交配置重训 D6（3 轮，1630 行，612 步，--low 6GB 档）'
    & .\train.ps1 --config configs\D6.json --low --dry-run
    if ($LASTEXITCODE) { throw "train dry-run failed $LASTEXITCODE" }
    & .\train.ps1 --config configs\D6.json --low --execute
    if ($LASTEXITCODE) { throw "train failed $LASTEXITCODE" }
} else {
    Write-Host "[5/5] evaluate — 官方口径复评 dev（300 句），adapter = $adapter"
    & .\evaluate.ps1 --adapter $adapter --config configs\D6.json --split dev --execute
    if ($LASTEXITCODE) { throw "evaluate failed $LASTEXITCODE" }
}

Write-Host 'DONE.'
