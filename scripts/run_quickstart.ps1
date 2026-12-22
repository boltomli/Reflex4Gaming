# Thin wrapper around the official apus-reflex4/quickstart.sh for native Windows (Git Bash).
#
# Usage (run from the repository root):
#   pwsh -File scripts\run_quickstart.ps1 verify
#   pwsh -File scripts\run_quickstart.ps1 doctor
#   pwsh -File scripts\run_quickstart.ps1 check --depth 1
#   pwsh -File scripts\run_quickstart.ps1 decide --input examples/quick.jsonl --depth 3
#
# Relative paths in the arguments resolve inside apus-reflex4/ because the script
# changes directory there before calling quickstart.sh.
$root = Split-Path -Parent $PSScriptRoot
$up   = Join-Path $root 'apus-reflex4'
$rootSlashes = $root -replace '\\', '/'
if (-not $env:APUS_PYTHON)     { $env:APUS_PYTHON     = $rootSlashes + '/.build/venv/Scripts/python.exe' }
if (-not $env:APUS_CPP_HIDDEN) { $env:APUS_CPP_HIDDEN = $rootSlashes + '/.build/build-static/bin/cpp_vision_t.exe' }
if (-not $env:APUS_ENV_HOME)   { $env:APUS_ENV_HOME   = $rootSlashes + '/.build/apus-home' }
if (-not $env:PYTHONDONTWRITEBYTECODE) { $env:PYTHONDONTWRITEBYTECODE = '1' }
if (-not $env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS = '2' }
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$bashPath = '/' + ($up -replace ':', '' -replace '\\', '/').ToLower() + '/quickstart.sh'
Push-Location $up
try { & bash $bashPath @args; $code = $LASTEXITCODE } finally { Pop-Location }
exit $code
