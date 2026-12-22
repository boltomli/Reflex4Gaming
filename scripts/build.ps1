# Build the Windows native binaries for APUS-Reflex4 serve mode.
#
#   pwsh -File scripts\build.ps1            # configure/make mtmd + compile cpp_vision_t.exe (CPU)
#   pwsh -File scripts\build.ps1 -SkipLibs  # only recompile cpp_vision_t.exe
#   pwsh -File scripts\build.ps1 -Vulkan    # optional Vulkan build: cpp_vision_t_vk.exe (GPU vision tower)
#
# Toolchain: MinGW-w64 g++ (e.g. MSYS2, w64devkit), cmake and make.
# Put them on PATH or set APUS_TOOLCHAIN_DIR to the directory holding g++/cmake.
# The Vulkan target also needs the Vulkan SDK; set VULKAN_SDK or pass -VulkanSdk.
param(
    [int]$Jobs = 8,
    [switch]$SkipLibs,
    [switch]$Vulkan,
    [string]$VulkanSdk = $env:VULKAN_SDK,
    [string]$ToolchainDir = $env:APUS_TOOLCHAIN_DIR,
    [string]$Make = $env:APUS_MAKE
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$up   = Join-Path $root 'apus-reflex4'
$pin  = 'ca717f3052fc52acb9c0849df901ced6dab34150'
$src  = Join-Path $root ".build\llama.cpp-$pin"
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
# The Vulkan target adds an optional GPU vision tower (APUS_VISION_GPU=1 / --vision-gpu).
Build-Exe (Join-Path $root 'native\cpp_vision_serve.cpp') $outName $extra $logName
Write-Host "[build] done: $bin"
