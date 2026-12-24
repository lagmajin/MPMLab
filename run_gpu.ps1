# Builds MPMLab, checks the CUDA backend on this GPU and renders the film.
# Everything is also written to gpu_run.log.
#   .\run_gpu.ps1                 full run
#   .\run_gpu.ps1 -Quick          small test film first
#   .\run_gpu.ps1 -Dx 0.006       finer (0.008 is the default, 0.89 M particles)
param([switch]$Quick, [double]$Dx = 0.008, [int]$Samples = 48, [string]$Out = "film.mp4")

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$log = Join-Path $PSScriptRoot "gpu_run.log"
Set-Content -Path $log -Value ("start " + (Get-Date -Format s)) -Encoding utf8

function Step([string]$name, [scriptblock]$body) {
    "== $name" | Tee-Object -Variable line | Out-Host
    Add-Content -Path $log -Value $line -Encoding utf8
    & $body 2>&1 | ForEach-Object {
        $text = "$_"
        Write-Host $text
        Add-Content -Path $log -Value $text -Encoding utf8
    }
    if ($LASTEXITCODE -ne 0) {
        $text = "FAILED: $name (exit code $LASTEXITCODE)"
        Write-Host $text -ForegroundColor Red
        Add-Content -Path $log -Value $text -Encoding utf8
        exit 1
    }
}

$dxText = $Dx.ToString([Globalization.CultureInfo]::InvariantCulture)
$film = @("--backend", "cuda", "--dx", $dxText, "--samples", $Samples, "--out", $Out)
if ($Quick) { $film = @("--backend", "cuda", "--dx", "0.02", "--seconds", "1", "--samples", "16", "--out", "quick.mp4") }

Step "GPU" { nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv }
Step "configure" { cmake -S . -B build }
Step "build" { cmake --build build --config Release }
Step "CUDA tests" { & .\build\Release\test_mpm.exe cuda }
Step "film" { & .\build\Release\mpmfilm.exe @film }
Add-Content -Path $log -Value ("finished " + (Get-Date -Format s)) -Encoding utf8
Write-Host "Done. See gpu_run.log"
