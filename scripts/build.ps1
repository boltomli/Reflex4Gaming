# Build the Windows native binaries for APUS-Reflex4 serve mode.
#
#   pwsh -File scripts\build.ps1                   # configure/make mtmd + compile cpp_vision_t.exe (CPU)
#   pwsh -File scripts\build.ps1 -SkipLibs         # only recompile cpp_vision_t.exe
#   pwsh -File scripts\build.ps1 -Vulkan           # optional Vulkan build: cpp_vision_t_vk.exe (GPU vision tower)
#   pwsh -File scripts\build.ps1 -Cuda             # optional CUDA build: cpp_vision_t_cuda.exe (GPU vision tower)
#   pwsh -File scripts\build.ps1 -Cuda -SkipLibs   # only relink the CUDA exe (+ copy runtime DLLs)
#
# CPU/Vulkan toolchain: MinGW-w64 g++ (e.g. MSYS2, w64devkit), cmake and make.
# Put them on PATH or set APUS_TOOLCHAIN_DIR to the directory holding g++/cmake.
# The Vulkan target also needs the Vulkan SDK; set VULKAN_SDK or pass -VulkanSdk.
# The CUDA target needs the CUDA Toolkit (nvcc), Visual Studio C++ build tools (MSVC)
# and Ninja; set CUDA_PATH or pass -CudaPath. -CudaArch defaults to 'native'
# (CMake >= 3.24) and can be pinned, e.g. -CudaArch 89.
param(
    [int]$Jobs = 8,
    [switch]$SkipLibs,
    [switch]$Vulkan,
    [switch]$Cuda,
    [string]$VulkanSdk = $env:VULKAN_SDK,
    [string]$ToolchainDir = $env:APUS_TOOLCHAIN_DIR,
    [string]$Make = $env:APUS_MAKE,
    [string]$CudaPath = $env:CUDA_PATH,
    [string]$CudaArch = $env:APUS_CUDA_ARCH
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$up   = Join-Path $root 'apus-reflex4'
$pin  = 'ca717f3052fc52acb9c0849df901ced6dab34150'
$src  = Join-Path $root ".build\llama.cpp-$pin"

function Resolve-CudaToolkit([string]$Explicit) {
    if ($Explicit) {
        if (Test-Path (Join-Path $Explicit 'bin\nvcc.exe')) { return (Resolve-Path $Explicit).Path }
        throw "nvcc.exe not found under -CudaPath: $Explicit"
    }
    if ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH 'bin\nvcc.exe'))) {
        return (Resolve-Path $env:CUDA_PATH).Path
    }
    if ($env:ProgramFiles) {
        $base = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA'
        if (Test-Path $base) {
            $found = Get-ChildItem $base -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'bin\nvcc.exe') } |
                Sort-Object { try { [version]($_.Name -replace '^[vV]', '') } catch { [version]'0.0' } } -Descending
            if ($found) { return $found[0].FullName }
        }
    }
    throw 'CUDA toolkit not found. Install the CUDA Toolkit, set CUDA_PATH, or pass -CudaPath.'
}

function Import-MsvcEnvironment([string]$Bld) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) { throw 'vswhere.exe not found. Install Visual Studio 2022 with the C++ build tools.' }
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($LASTEXITCODE -ne 0 -or -not $vs) { throw 'MSVC C++ build tools not found (Visual Studio 2022, Desktop development with C++).' }
    $vs = ($vs | Select-Object -First 1).Trim()
    $vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
    if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found under $vs" }
    New-Item -ItemType Directory -Force -Path $Bld | Out-Null
    $envCmd = Join-Path $Bld 'vcvars-env.cmd'
    [IO.File]::WriteAllText($envCmd, "@echo off
call `"$vcvars`" >nul 2>&1
set
")
    $lines = & cmd.exe /d /c $envCmd
    if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat failed: $vcvars" }
    foreach ($line in $lines) {
        $i = $line.IndexOf('=')
        if ($i -gt 0) { [Environment]::SetEnvironmentVariable($line.Substring(0, $i), $line.Substring($i + 1), 'Process') }
    }
}

function Build-CudaServe {
    $cuda = Resolve-CudaToolkit $CudaPath
    $env:CUDA_PATH = $cuda
    Import-MsvcEnvironment $bld
    $env:CUDA_PATH = $cuda
    $env:PATH = "$(Join-Path $cuda 'bin');$env:PATH"
    $ninjaCmd = Get-Command ninja -ErrorAction SilentlyContinue
    $ninja = if ($ninjaCmd) { $ninjaCmd.Source } else { $null }
    if (-not $ninja) {
        $vs = & (Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe') -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vs) {
            $cand = Join-Path ($vs | Select-Object -First 1).Trim() 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
            if (Test-Path $cand) { $ninja = $cand }
        }
    }
    if (-not $ninja) { throw 'ninja not found (expected in Visual Studio or on PATH).' }
    if (-not $SkipLibs) {
        $cmake = Get-Command cmake -ErrorAction SilentlyContinue
        if (-not $cmake) { throw 'cmake is required unless -SkipLibs is given.' }
        $log = Join-Path $root '.build\build-libs-cuda.log'
        $nvcc = Join-Path $cuda 'bin\nvcc.exe'
        $arch = if ($CudaArch) { $CudaArch } else { 'native' }
        $cmakeArgs = @('-S', $src, '-B', $bld, '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=OFF',
            "-DCMAKE_CUDA_COMPILER=$nvcc", "-DCMAKE_CUDA_ARCHITECTURES=$arch",
            "-DCMAKE_MAKE_PROGRAM=$ninja",
            '-DGGML_CUDA=ON', '-DGGML_VULKAN=OFF', '-DGGML_METAL=OFF', '-DGGML_OPENMP=OFF',
            '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_SERVER=OFF',
            '-DLLAMA_BUILD_TOOLS=ON', '-DLLAMA_OPENSSL=OFF', '-DGGML_CCACHE=OFF')
        & $cmake.Source @cmakeArgs *> $log
        if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 30; throw "cmake configure failed (see $log)" }
        & $cmake.Source --build $bld --target mtmd --parallel $Jobs *>> $log
        if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 30; throw "cmake build mtmd failed (see $log)" }
        Write-Host '[build] static libs built (mtmd, llama, ggml, ggml-cuda)'
    }
    $cl = Get-Command cl.exe -ErrorAction SilentlyContinue
    if (-not $cl) { throw 'cl.exe not found after importing vcvars64.bat.' }
    New-Item -ItemType Directory -Force -Path $bin | Out-Null
    $outExe = Join-Path $bin 'cpp_vision_t_cuda.exe'
    $logName = Join-Path $root '.build\build-serve-cuda.log'
    $clArgs = @('/nologo', '/MD', '/std:c++17', '/O2', '/EHsc', '/utf-8',
        '/DNDEBUG', '/DAPUS_MTMD', '/D_CRT_SECURE_NO_WARNINGS',
        "/I$(Join-Path $src 'include')", "/I$(Join-Path $src 'src')", "/I$(Join-Path $src 'ggml\include')",
        "/I$(Join-Path $src 'vendor')", "/I$(Join-Path $src 'tools\mtmd')", "/I$(Join-Path $up 'runtime')",
        "/Fo$bin\\", "/Fe$outExe",
        (Join-Path $root 'native\cpp_vision_serve.cpp'),
        '/link',
        "/LIBPATH:$(Join-Path $bld 'tools\mtmd')", "/LIBPATH:$(Join-Path $bld 'src')",
        "/LIBPATH:$(Join-Path $bld 'ggml\src')", "/LIBPATH:$(Join-Path $bld 'ggml\src\ggml-cuda')",
        "/LIBPATH:$(Join-Path $bld 'vendor\wuffs')", "/LIBPATH:$(Join-Path $bld 'vendor\hash')",
        "/LIBPATH:$(Join-Path $cuda 'lib\x64')",
        'mtmd.lib', 'llama.lib', 'ggml.lib', 'ggml-cpu.lib', 'ggml-cuda.lib', 'ggml-base.lib',
        'vendor-wuffs.lib', 'vendor-hash.lib',
        'cudart.lib', 'cublas.lib', 'cublasLt.lib', 'cuda.lib', 'advapi32.lib')
    & $cl.Source @clArgs *> $logName
    if ($LASTEXITCODE -ne 0) { Get-Content $logName -Tail 30; throw "compile failed: native\cpp_vision_serve.cpp (see $logName)" }
    # Keep the CUDA runtime DLLs next to the exe so the daemon can launch it from any shell.
    $dllDirs = @((Join-Path $cuda 'bin\x64'), (Join-Path $cuda 'bin'))
    foreach ($pattern in 'cudart64_*.dll', 'cublas64_*.dll', 'cublasLt64_*.dll') {
        $dll = $null
        foreach ($d in $dllDirs) {
            if (-not (Test-Path $d)) { continue }
            $dll = Get-ChildItem $d -Filter $pattern -File -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($dll) { break }
        }
        if (-not $dll) { throw "CUDA runtime DLL matching $pattern not found under $cuda. Install the full CUDA Toolkit." }
        Copy-Item $dll.FullName -Destination $bin -Force
    }
    $mb = [math]::Round((Get-Item $outExe).Length / 1MB, 1)
    Write-Host "[build] cpp_vision_t_cuda.exe ($mb MB, CUDA runtime DLLs copied next to it)"
}

if ($Cuda) {
    if ($Vulkan) { throw 'Choose either -Vulkan or -Cuda.' }
    if (-not (Test-Path (Join-Path $up 'runtime\cpp_hidden.cpp'))) {
        throw "Missing $up\runtime. Run scripts\setup.ps1 first."
    }
    if (-not (Test-Path (Join-Path $src 'CMakeLists.txt'))) {
        throw "Missing $src. Run scripts\setup.ps1 first."
    }
    $bld = Join-Path $root '.build\build-cuda'
    $bin = Join-Path $bld 'bin'
    Build-CudaServe
    Write-Host "[build] done: $bin"
    return
}

if ($Vulkan) {
    $bld = Join-Path $root '.build\build-vulkan'
    $outName = 'cpp_vision_t_vk.exe'
} else {
    $bld = Join-Path $root '.build\build-static'
    $outName = 'cpp_vision_t.exe'
}
$bin = Join-Path $bld 'bin'

if ($Vulkan -and -not $VulkanSdk) {
    throw 'Set $env:VULKAN_SDK or pass -VulkanSdk to build the Vulkan target.'
}
if ($ToolchainDir) { $env:PATH = "$ToolchainDir;$env:PATH" }
if ($Vulkan -and $VulkanSdk) {
    $env:VULKAN_SDK = $VulkanSdk
    $env:VK_SDK_PATH = $VulkanSdk
    if (Test-Path (Join-Path $VulkanSdk 'Bin')) { $env:PATH = "$(Join-Path $VulkanSdk 'Bin');$env:PATH" }
}
$gpp = Get-Command g++ -ErrorAction SilentlyContinue
if (-not $gpp) {
    throw 'g++ not found. Add MinGW-w64 bin to PATH or set $env:APUS_TOOLCHAIN_DIR.'
}
$cmake = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $Make) {
    $mk = Get-Command make -ErrorAction SilentlyContinue
    if ($mk) { $Make = $mk.Source }
}
if (-not (Test-Path (Join-Path $up 'runtime\cpp_hidden.cpp'))) {
    throw "Missing $up\runtime. Run scripts\setup.ps1 first."
}
if (-not (Test-Path (Join-Path $src 'CMakeLists.txt'))) {
    throw "Missing $src. Run scripts\setup.ps1 first."
}
New-Item -ItemType Directory -Force -Path $bin | Out-Null

if (-not $SkipLibs) {
    if (-not $cmake -or -not $Make) { throw 'cmake and make are required unless -SkipLibs is given.' }
    $tag = if ($Vulkan) { '-vulkan' } else { '' }
    $log = Join-Path $root ".build\build-libs$tag.log"
    $vkFlag = if ($Vulkan) { '-DGGML_VULKAN=ON' } else { '-DGGML_VULKAN=OFF' }
    $cmakeArgs = @('-S', $src, '-B', $bld, '-G', 'MinGW Makefiles',
        '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=OFF', '-DGGML_METAL=OFF', '-DGGML_CUDA=OFF',
        $vkFlag,
        '-DGGML_OPENMP=OFF', '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF',
        '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_TOOLS=ON', '-DLLAMA_OPENSSL=OFF', '-DGGML_CCACHE=OFF',
        '-DCMAKE_C_COMPILER=gcc', '-DCMAKE_CXX_COMPILER=g++', "-DCMAKE_MAKE_PROGRAM=$Make")
    & $cmake @cmakeArgs *> $log
    if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 30; throw "cmake configure failed (see $log)" }
    & $Make -C $bld "-j$Jobs" mtmd *>> $log
    if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 30; throw "make mtmd failed (see $log)" }
    Write-Host "[build] static libs built (mtmd, llama, ggml$(if ($Vulkan) {', ggml-vulkan' }))"
}

if ($Vulkan) {
    $libArgs = @(
        "-L$bld\tools\mtmd", "-L$bld\src", "-L$bld\ggml\src", "-L$bld\ggml\src\ggml-vulkan",
        "-L$bld\vendor\wuffs", "-L$bld\vendor\hash", "-L$bld\vk-shaderc\lib\Release", "-L$VulkanSdk\Lib",
        '-lmtmd', '-lllama', '-Wl,--start-group', '-l:ggml-vulkan.a', '-l:ggml.a', '-l:ggml-cpu.a',
        '-l:ggml-base.a', '-Wl,--end-group', '-l:libvendor-wuffs.a', '-l:libvendor-hash.a',
        '-l:shaderc_combined.a', '-l:vulkan-1.lib'
    )
    $extra = @("-I$VulkanSdk\Include", "-I$up\runtime")
    $logName = 'build-serve-vulkan.log'
} else {
    $libArgs = @(
        "-L$bld\tools\mtmd", "-L$bld\src", "-L$bld\ggml\src", "-L$bld\vendor\wuffs",
        '-lmtmd', '-lllama', '-l:ggml.a', '-l:ggml-cpu.a', '-l:ggml-base.a', '-l:libvendor-wuffs.a'
    )
    $extra = @("-I$up\runtime")
    $logName = 'build-serve.log'
}
function Build-Exe([string]$Source, [string]$OutName, [string[]]$Extra, [string]$LogName) {
    $log = Join-Path $root ".build\$LogName"
    $gargs = @('-std=c++17', '-O2', '-Wall', '-Wextra',
        "-I$src\include", "-I$src\src", "-I$src\ggml\include", "-I$src\vendor", "-I$src\tools\mtmd") +
        $Extra + @($Source, '-DNDEBUG', '-DAPUS_MTMD') + $libArgs + @('-o', (Join-Path $bin $OutName))
    & $gpp.Source @gargs *> $log
    if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 30; throw "compile failed: $Source (see $log)" }
    $mb = [math]::Round((Get-Item (Join-Path $bin $OutName)).Length / 1MB, 1)
    Write-Host "[build] $OutName ($mb MB)"
}

# cpp_vision_t.exe keeps every official mode (hidden/generate/vision/vision-generate/
# tokenize/validate) and adds serve, APUS_NCTX, APUS_BATCH and binary stdio.
# The Vulkan/CUDA targets add an optional GPU vision tower (APUS_VISION_GPU=1 / --vision-gpu).
Build-Exe (Join-Path $root 'native\cpp_vision_serve.cpp') $outName $extra $logName
Write-Host "[build] done: $bin"
