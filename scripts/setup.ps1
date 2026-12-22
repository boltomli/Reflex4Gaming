# One-time environment setup for APUS-Reflex4 on native Windows (PowerShell 7+).
#
#   1. Downloads the official snapshot into ./apus-reflex4 (resume-friendly; skip complete files)
#   2. Creates .build/venv (Python 3.12 + torch 2.8.0 CPU + transformers 5.27.1 + ...)
#   3. Downloads and extracts the pinned llama.cpp source into .build (SHA-256 checked)
#      and applies the MinGW-w64 compatibility shim to ggml-cpu.c
#
# Usage:
#   pwsh -File scripts\setup.ps1
#   pwsh -File scripts\setup.ps1 -SkipSnapshot      # already downloaded
#   pwsh -File scripts\setup.ps1 -Endpoint https://huggingface.co/apus-ailab/APUS-Reflex4-GGUF-Q4_K_M
param(
    [string]$Endpoint = 'https://hf-mirror.com/apus-ailab/APUS-Reflex4-GGUF-Q4_K_M',
    [switch]$SkipSnapshot,
    [switch]$SkipVenv,
    [switch]$SkipLlamaCpp
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$up = Join-Path $root 'apus-reflex4'
$build = Join-Path $root '.build'
New-Item -ItemType Directory -Force -Path $up, $build | Out-Null
$log = Join-Path $build 'setup.log'
function Log($m) {
    $line = (Get-Date -Format 'HH:mm:ss') + ' ' + $m
    Add-Content -Path $log -Value $line
    Write-Host $line
}
function Invoke-Checked([string]$what) {
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" }
}

# ---------------------------------------------------------------- 1) snapshot
if (-not $SkipSnapshot) {
    if ($Endpoint -notmatch '^(https?://[^/]+)/(.+?)/?$') { throw "Unrecognised -Endpoint: $Endpoint" }
    $hostUrl = $Matches[1]
    $repo = $Matches[2]
    $treeFile = Join-Path $build 'snapshot-tree.json'
    & curl.exe -fsSL --max-time 60 -o $treeFile "$hostUrl/api/models/$repo/tree/main?recursive=true"
    Invoke-Checked 'snapshot tree request'
    $tree = Get-Content -Raw -Path $treeFile | ConvertFrom-Json
    $files = @($tree | Where-Object { $_.type -eq 'file' } | Sort-Object size)
    $totalGb = [math]::Round((($files | Measure-Object size -Sum).Sum) / 1GB, 2)
    Log "snapshot: $($files.Count) files, $totalGb GB -> $up"
    foreach ($f in $files) {
        $rel = $f.path
        $out = Join-Path $up ($rel -replace '/', '\')
        $dir = Split-Path $out -Parent
        if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
        if ((Test-Path -LiteralPath $out) -and ((Get-Item -LiteralPath $out).Length -eq $f.size)) {
            Log "skip (complete) $rel"
            continue
        }
        $url = "$hostUrl/$repo/resolve/main/" + ($rel -replace ' ', '%20')
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $ok = $false
        for ($try = 1; $try -le 20; $try++) {
            & curl.exe -sL -C - --retry 5 --retry-delay 3 --retry-all-errors --connect-timeout 20 --max-time 5400 -o $out $url
            if ((Test-Path -LiteralPath $out) -and ((Get-Item -LiteralPath $out).Length -eq $f.size)) { $ok = $true; break }
            $have = if (Test-Path -LiteralPath $out) { (Get-Item -LiteralPath $out).Length } else { 0 }
            Log "retry $try for $rel (have $have / $($f.size) bytes)"
            Start-Sleep -Seconds 3
        }
        if (-not $ok) { throw "download failed: $rel" }
        $mb = [math]::Round($f.size / 1MB, 2)
        Log "done $rel ($mb MB, $([math]::Round($sw.Elapsed.TotalSeconds,1)) s)"
    }
    Log 'snapshot complete'
}

# ------------------------------------------------------------------- 2) venv
$py = Join-Path $build 'venv\Scripts\python.exe'
if (-not $SkipVenv) {
    if (-not (Test-Path -LiteralPath $py)) {
        $uv = Get-Command uv -ErrorAction SilentlyContinue
        if ($uv) {
            & uv venv (Join-Path $build 'venv') --python 3.12
        } else {
            $py312 = Get-Command python -ErrorAction SilentlyContinue
            if (-not $py312) { throw 'Python 3.12 (or uv) is required to create .build/venv.' }
            & python -m venv (Join-Path $build 'venv')
        }
        Invoke-Checked 'create venv'
    }
    $probe = & $py -c "import importlib.util as u; print(all(u.find_spec(m) for m in ['torch','transformers','safetensors','numpy','sentencepiece','PIL']))"
    if ($probe.Trim() -ne 'True') {
        $uv = Get-Command uv -ErrorAction SilentlyContinue
        if ($uv) {
            & uv pip install --python $py --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
            Invoke-Checked 'install torch'
            & uv pip install --python $py transformers==5.27.1 safetensors numpy sentencepiece pillow
            Invoke-Checked 'install python deps'
        } else {
            & $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
            Invoke-Checked 'install torch'
            & $py -m pip install transformers==5.27.1 safetensors numpy sentencepiece pillow
            Invoke-Checked 'install python deps'
        }
    }
    Log 'venv ready'
}

# -------------------------------------------------------------- 3) llama.cpp
if (-not $SkipLlamaCpp) {
    $pin = 'ca717f3052fc52acb9c0849df901ced6dab34150'
    $sha = '1db4c0cef42bca8aea9f651de239b659bcc0818f881eda4c85259d2a21b40a32'
    $src = Join-Path $build "llama.cpp-$pin"
    if (-not (Test-Path -LiteralPath (Join-Path $src 'CMakeLists.txt'))) {
        $tar = Join-Path $build 'upstream.tar.gz'
        $good = (Test-Path -LiteralPath $tar) -and ((Get-FileHash -LiteralPath $tar -Algorithm SHA256).Hash.ToLower() -eq $sha)
        if (-not $good) {
            & curl.exe -fLsS --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$pin" -o $tar
            Invoke-Checked 'download llama.cpp'
            if ((Get-FileHash -LiteralPath $tar -Algorithm SHA256).Hash.ToLower() -ne $sha) {
                throw 'llama.cpp tarball SHA-256 mismatch'
            }
        }
        & tar.exe -xzf $tar -C $build
        Invoke-Checked 'extract llama.cpp'
        Log "llama.cpp extracted: $src"
    }
    # MinGW-w64 headers lack THREAD_POWER_THROTTLING_STATE used below.
    $file = Join-Path $src 'ggml\src\ggml-cpu\ggml-cpu.c'
    $text = Get-Content -Raw -LiteralPath $file
    if ($text -notmatch '_THREAD_POWER_THROTTLING_STATE_LOCAL') {
        $shim = @'
#if defined(_WIN32) && _WIN32_WINNT >= 0x0602
#ifndef THREAD_POWER_THROTTLING_CURRENT_VERSION
/* MinGW-w64 header compatibility: Windows SDK defines this in processthreadsapi.h */
typedef struct _THREAD_POWER_THROTTLING_STATE_LOCAL {
    ULONG Version;
    ULONG ControlMask;
    ULONG StateMask;
} THREAD_POWER_THROTTLING_STATE;
#define THREAD_POWER_THROTTLING_CURRENT_VERSION 1
#define THREAD_POWER_THROTTLING_EXECUTION_SPEED 0x1
#endif
#endif
'@
        $pattern = '(?m)^([ \t]*)#if _WIN32_WINNT >= 0x0602\r?\n[ \t]*THREAD_POWER_THROTTLING_STATE t;'
        if ([regex]::IsMatch($text, $pattern)) {
            $shimLf = ($shim -replace "\r\n", "`n") + "`n"
            $new = [regex]::Replace($text, $pattern, { param($m) $shimLf + $m.Value }, 1)
            [System.IO.File]::WriteAllText($file, $new, [System.Text.UTF8Encoding]::new($false))
            Log 'applied MinGW THREAD_POWER_THROTTLING_STATE shim to ggml-cpu.c'
        } else {
            Log 'WARN: MinGW shim insertion point not found in ggml-cpu.c (already patched upstream?)'
        }
    }
}

Log 'setup complete. Next: pwsh -File scripts\build.ps1'
