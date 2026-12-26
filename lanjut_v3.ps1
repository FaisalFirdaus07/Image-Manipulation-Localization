Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'train(_v3)?\.py' }
if ($busy) { Write-Host "Training lain masih berjalan. Tunggu sampai selesai, lalu jalankan lagi."; exit 1 }

foreach ($r in "balanced", "old") {
    & $py train_v3.py --model dual_unet --recipe $r --resume
    if ($LASTEXITCODE -ne 0) { Write-Host "GAGAL: training $r"; exit 1 }
    foreach ($d in "synthetic/test", "cocoglide/test", "casia1_native/test", "casia2_v3/test") {
        Write-Host "Uji $r di $d ..."
        $opt = @(); if ($d -notlike "synthetic*") { $opt = @("--binary") }
        & $py evaluate.py "runs/stage3/dual_unet_$r/best.pt" "data/$d" @opt | Out-Null
        if ($LASTEXITCODE -ne 0) { Write-Host "GAGAL: uji $r di $d"; exit 1 }
    }
}
& $py report.py
Write-Host "SELESAI."
