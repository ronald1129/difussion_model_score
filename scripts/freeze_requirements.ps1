$ErrorActionPreference = "Stop"

$VenvPython = Join-Path $PWD ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found. Create it first with scripts/create_env.ps1"
}

New-Item -ItemType Directory -Force -Path .\requirements | Out-Null
& $VenvPython -m pip freeze | Set-Content -LiteralPath .\requirements\lock.txt
Write-Host "Wrote requirements\\lock.txt"

