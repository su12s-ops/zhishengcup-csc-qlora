$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $py = '.\.venv-gpu\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $py)) { throw 'Run .\setup.ps1 first' }
    & $py -X utf8 -B project.py check_env @args
    exit $LASTEXITCODE
} finally { Pop-Location }
