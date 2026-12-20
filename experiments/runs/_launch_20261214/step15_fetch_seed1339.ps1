# Passo 15 (EXP12): scarica in una cartella di appoggio (ignorata da Git) le evidenze di
# CD-C0-s1339 e A2M32v2-40lin-fullce-LRk4-s1339 dal nuovo account (nessun .pt), lo stato delle app
# e il report costi del 14-15/12. Non tocca la repo e non usa GPU. Lancia dalla cartella del progetto:
#   powershell -ExecutionPolicy Bypass -File runs\_launch\step15_fetch_seed1339.ps1 -ModalProfile <workspace>
param([Parameter(Mandatory=$true)][string]$ModalProfile)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:MODAL_PROFILE = $ModalProfile
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$stage = Join-Path $PSScriptRoot "exp12"
if (Test-Path $stage) { Write-Host "STOP: $stage esiste gia'"; exit 2 }
$cur = (py -m modal profile current 2>&1 | Out-String).Trim()
if ($cur -ne $ModalProfile) { Write-Host "STOP: profilo attivo '$cur', atteso '$ModalProfile'"; exit 1 }
New-Item -ItemType Directory $stage | Out-Null
$log = Join-Path $stage "step15.log"
function Log($m) { $m | Out-File $log -Append -Encoding utf8; Write-Host $m }
Log "start $(Get-Date -Format o); profilo $cur"
function Get-Vol($remote, $destDir) {
  py -m modal volume get miniple-workspace $remote $destDir
  if ($LASTEXITCODE -ne 0) { Log "STOP: download fallito: $remote"; exit 3 }
}
$ErrorActionPreference = "Continue"
py -m modal app list --json 2>&1 | Out-File (Join-Path $stage "app_list.json") -Encoding utf8
$ErrorActionPreference = "Stop"
foreach ($id in "CD-C0-s1339","A2M32v2-40lin-fullce-LRk4-s1339") {
  Get-Vol "/artifacts/$id" $stage
  $dest = Join-Path $stage $id
  foreach ($f in "metrics.jsonl","train.log","status","prepare.log","losses.png","losses.svg") { Get-Vol "/runs/$id/$f" $dest }
  Log "$id scaricata: $((Get-ChildItem $dest -File).Count) file"
}
$ErrorActionPreference = "Continue"
py -m modal billing report --start 2026-12-14 --end 2026-12-16 --resolution h --show-resources --json 2>&1 | Out-File (Join-Path $stage "billing_report_hourly.json") -Encoding utf8
$ErrorActionPreference = "Stop"
foreach ($f in "step13_upload_3b_nuovo_account.ps1","step13_upload_3b_nuovo_account.log","step14_seed1339.ps1","step14_seed1339.log","step14_app_list_before.json",
               "CD-C0-s1339.out","CD-C0-s1339.err","A2M32v2-40lin-fullce-LRk4-s1339.out","A2M32v2-40lin-fullce-LRk4-s1339.err") {
  $src = Join-Path $PSScriptRoot $f
  if (Test-Path $src) { Copy-Item $src (Join-Path $stage "launch_$f") }
}
$heavy = Get-ChildItem -Recurse -File $stage | Where-Object { $_.Extension -in ".pt", ".bin" }
if ($heavy) { Log "STOP: trovati file pesanti: $($heavy.FullName -join ', ')"; exit 5 }
Log "Fatto $(Get-Date -Format o)"
Write-Host "Finito. Avvisa Claude."
