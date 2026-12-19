$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$cuSrc = Join-Path $scriptDir "glacier_vision_kernels.cu"
$ptxOut = Join-Path $scriptDir "glacier_vision_kernels.ptx"
$hsacoOut = Join-Path $scriptDir "glacier_vision_kernels.hsaco"

$nvccCandidates = @(
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\nvcc.exe"
)
$nvcc = $nvccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $nvcc) { $nvcc = "nvcc" }

$cl = Get-ChildItem "C:\Program Files\Microsoft Visual Studio" -Recurse -Filter "cl.exe" -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match 'Hostx64\\x64\\cl\.exe$' } |
    Sort-Object FullName |
    Select-Object -First 1 -ExpandProperty FullName

$nvccArgs = @("-ptx", "-O3", "--gpu-architecture=compute_75", "-allow-unsupported-compiler")
if ($cl) {
    $clDir = Split-Path -Parent $cl
    $nvccArgs += @("-ccbin", $clDir)
}
$nvccArgs += @("-o", $ptxOut, $cuSrc)

Write-Host "Compiling Vision PTX via $nvcc..."
& $nvcc @nvccArgs
if ($LASTEXITCODE -ne 0) { throw "nvcc PTX compile failed with exit $LASTEXITCODE" }

$rocmHost = $env:GLACIER_ROCM_HOST
if ([string]::IsNullOrWhiteSpace($rocmHost)) {
    Write-Warning "GLACIER_ROCM_HOST is not set; skipping remote HIP HSACO compilation."
} else {
    Write-Host "Compiling Vision COv5 HSACO via $rocmHost hipcc..."
    $remoteDir = "/tmp/glacier_vision_kernels_build"
    ssh -o BatchMode=yes $rocmHost "mkdir -p $remoteDir"
    scp -q "$scriptDir\hip_compat.cuh" "$cuSrc" "${rocmHost}:$remoteDir/"
    ssh -o BatchMode=yes $rocmHost "/usr/bin/hipcc --genco -O3 -mcode-object-version=5 -D__HIP_PLATFORM_AMD__ -x hip --offload-arch=gfx1100 --offload-arch=gfx1150 --offload-arch=gfx1200 --offload-arch=gfx1201 --offload-arch=gfx90a --offload-arch=gfx942 --offload-arch=gfx950 $remoteDir/glacier_vision_kernels.cu -o $remoteDir/glacier_vision_kernels.hsaco"
    if ($LASTEXITCODE -ne 0) { throw "hipcc HSACO compile failed with exit $LASTEXITCODE" }

    scp -q "${rocmHost}:$remoteDir/glacier_vision_kernels.hsaco" $hsacoOut
    ssh -o BatchMode=yes $rocmHost "rm -rf $remoteDir"
}

Get-Item $ptxOut, $hsacoOut -ErrorAction SilentlyContinue | Select-Object Name, Length
