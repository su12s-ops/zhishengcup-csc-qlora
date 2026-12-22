$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = "1"
$py = '.\.venv-gpu\Scripts\python.exe'
if (!(Test-Path -LiteralPath $py)) {
    if (Get-Command py.exe -ErrorAction SilentlyContinue) { & py.exe -3.11 -m venv .venv-gpu }
    elseif (Get-Command uv.exe -ErrorAction SilentlyContinue) { & uv.exe venv --python 3.11 --seed .venv-gpu }
    else { & python.exe -m venv .venv-gpu }
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& $py -c "import sys; assert sys.version_info[:2]==(3,11) and sys.maxsize>2**32"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $py -X utf8 -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0+cu126
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $py -X utf8 -m pip install -r requirements.txt
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $py -X utf8 -m pip check
exit $LASTEXITCODE
