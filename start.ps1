# Starts Descent. The first start installs Python and PyTorch into %USERPROFILE%\.descent (about 5 GB with GPU support).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$venv = Join-Path $env:USERPROFILE ".descent\venv"
$py = Join-Path $venv "Scripts\python.exe"
$ready = $false
if (Test-Path $py) { & $py -c "import importlib.util as u, sys; sys.exit(not (all(u.find_spec(m) for m in ('torch', 'numpy', 'transformers', 'datasets'))))"; $ready = $LASTEXITCODE -eq 0 }
if (-not $ready) {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Write-Host "Descent needs uv. Install it from https://docs.astral.sh/uv/ and start again."; exit 1 }
    Write-Host "First start: installing PyTorch and the Hugging Face libraries. This takes a few minutes."
    uv venv --python 3.12 --allow-existing $venv
    if ($LASTEXITCODE) { exit 1 }
    uv pip install --python $py torch numpy transformers datasets --torch-backend=auto
    if ($LASTEXITCODE) { exit 1 }
}
& $py -X utf8 -m descent.server @args
