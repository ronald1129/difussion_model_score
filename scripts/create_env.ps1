param(
    [string]$PythonExe = "",
    [string]$Cuda = "cu128"
)

$ErrorActionPreference = "Stop"

function Resolve-PythonExe {
    param([string]$Candidate)

    if ($Candidate -and (Test-Path $Candidate)) {
        return $Candidate
    }

    $commonCandidates = @(
        (Get-Command py -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
        (Get-Command python -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
        "C:\Users\admin\Documents\codex\.venv\Scripts\python.exe"
    ) | Where-Object { $_ }

    foreach ($item in $commonCandidates) {
        if (Test-Path $item) {
            return $item
        }
    }

    throw "No base Python interpreter found. Pass -PythonExe explicitly."
}

if (-not $PythonExe) {
    $PythonExe = Resolve-PythonExe
} else {
    $PythonExe = Resolve-PythonExe -Candidate $PythonExe
}

if (-not (Test-Path ".\.venv")) {
    & $PythonExe -m venv .venv
}

$VenvPython = Join-Path $PWD ".venv\Scripts\python.exe"

& $VenvPython -m pip install --upgrade pip setuptools wheel

if ($Cuda -eq "cpu") {
    & $VenvPython -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
} else {
    & $VenvPython -m pip install torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/$Cuda"
}

& $VenvPython -m pip install -r .\requirements\base.txt

Write-Host ""
Write-Host "Environment ready."
Write-Host "Activate with: .\.venv\Scripts\Activate.ps1"
