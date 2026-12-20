# Passo 18 (EXP13): scarica in una cartella di appoggio (ignorata da Git) le evidenze di
# A2M32v2-40lin-fullce-LRk3-s1337 (nessun .pt), lo stato delle app e il report costi del 20-21/12. Non tocca la repo e non usa GPU. Lancia dalla cartella del progetto:
#   powershell -ExecutionPolicy Bypass -File runs\_launch\step18_fetch_final_lrk3.ps1 -ModalProfile <workspace>
param([Parameter(Mandatory=$true)][string]$ModalProfile)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:MODAL_PROFILE = $ModalProfile
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$stage = Join-Path $PSScriptRoot "exp13"
if (Test-Path $stage) { Write-Host "STOP: $stage esiste gia'"; exit 2 }
$cur = (py -m modal profile current 2>&1 | Out-String).Trim()
if ($cur -ne $ModalProfile) { Write-Host "STOP: profilo attivo '$cur', atteso '$ModalProfile'"; exit 1 }
New-Item -ItemType Directory $stage | Out-Null
$log = Join-Path $stage "step18.log"
function Log($m) { $m | Out-File $log -Append -Encoding utf8; Write-Host $m }
Log "start $(Get-Date -Format o); profilo $cur"
function Get-Vol($remote, $destDir) {
  py -m modal volume get miniple-workspace $remote $destDir
  if ($LASTEXITCODE -ne 0) { Log "STOP: download fallito: $remote"; exit 3 }
}
$ErrorActionPreference = "Continue"
py -m modal app list --json 2>&1 | Out-File (Join-Path $stage "app_list.json") -Encoding utf8
$ErrorActionPreference = "Stop"
foreach ($id in "A2M32v2-40lin-fullce-LRk3-s1337") {
  Get-Vol "/artifacts/$id" $stage
  $dest = Join-Path $stage $id
  foreach ($f in "metrics.jsonl","train.log","status","prepare.log","losses.png","losses.svg") { Get-Vol "/runs/$id/$f" $dest }
  Log "$id scaricata: $((Get-ChildItem $dest -File).Count) file"
}
$ErrorActionPreference = "Continue"
py -m modal billing report --start 2026-12-20 --end 2026-12-22 --resolution h --show-resources --json 2>&1 | Out-File (Join-Path $stage "billing_report_hourly.json") -Encoding utf8
$ErrorActionPreference = "Stop"
foreach ($f in "step16_corpus_check.ps1","step16_corpus_check.log","step17_final_lrk3.ps1","step17_final_lrk3.log","step17_app_list_before.json",
               "A2M32v2-40lin-fullce-LRk3-s1337.out","A2M32v2-40lin-fullce-LRk3-s1337.err") {
  $src = Join-Path $PSScriptRoot $f
  if (Test-Path $src) { Copy-Item $src (Join-Path $stage "launch_$f") }
}
$heavy = Get-ChildItem -Recurse -File $stage | Where-Object { $_.Extension -in ".pt", ".bin" }
if ($heavy) { Log "STOP: trovati file pesanti: $($heavy.FullName -join ', ')"; exit 5 }
Log "Fatto $(Get-Date -Format o)"
Write-Host "Finito. Avvisa Claude."
