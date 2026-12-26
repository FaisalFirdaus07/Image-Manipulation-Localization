Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'train\.py' }
if ($busy) { Write-Host "Training lain masih berjalan. Tunggu sampai selesai, lalu jalankan lagi."; exit 1 }

foreach ($m in "dual_unet", "rgb_unet") {
    & $py train.py --model $m --out runs/stage2 --epochs 10 --resume
    if ($LASTEXITCODE -ne 0) { Write-Host "GAGAL: training $m"; exit 1 }
}
foreach ($m in "dual_unet", "rgb_unet") {
    foreach ($d in "synthetic/test", "cocoglide/test", "casia1/test", "casia1_native/test") {
        Write-Host "Uji $m di $d ..."
        $opt = @(); if ($d -notlike "synthetic*") { $opt = @("--binary") }
        & $py evaluate.py "runs/stage2/$m/best.pt" "data/$d" @opt | Out-Null
        if ($LASTEXITCODE -ne 0) { Write-Host "GAGAL: uji $m di $d"; exit 1 }
    }
}
& $py report.py
Write-Host "SELESAI. Demo web: .\.venv\Scripts\python.exe app.py"
