# Passo 5: scarica dal volume Modal le evidenze delle 5 prove brevi e gli hash di mini_200m
# (nessun checkpoint .pt), poi crea il branch exp/lr-pilot-evidence con un commit e lo carica.
# Salvare questo file in runs\_launch\ e lanciare dalla cartella del progetto:
#   powershell -ExecutionPolicy Bypass -File runs\_launch\step5_download.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$log = Join-Path $PSScriptRoot "step5_download.log"
function Log($m) { $m | Out-File $log -Append -Encoding utf8; Write-Host $m }
"start $(Get-Date -Format o)" | Out-File $log -Encoding utf8

if ((git branch --show-current).Trim() -ne "main") { Log "STOP: non sei su main"; exit 2 }
git pull --quiet
if (git status --porcelain) { Log "STOP: albero Git non pulito"; exit 2 }

function Get-Vol($remote, $destDir) {
  # destDir deve esistere: Modal ci mette dentro file o cartella con il nome remoto.
  py -m modal volume get miniple-workspace $remote $destDir
  if ($LASTEXITCODE -ne 0) { Log "STOP: download fallito: $remote"; exit 3 }
}

$runsDir = Join-Path $repo "experiments\runs"
$ids = "0.5","1","1.5","2","3" | ForEach-Object { "PILOT-LR-k$_-s1337" }
foreach ($id in $ids) {
  $dest = Join-Path $runsDir $id
  if (Test-Path $dest) { Log "STOP: $dest esiste gia'"; exit 4 }
  Get-Vol "/artifacts/$id" $runsDir          # -> experiments\runs\<ID>\...
  foreach ($f in "metrics.jsonl","train.log","status","prepare.log","losses.png","losses.svg") {
    Get-Vol "/runs/$id/$f" $dest            # -> experiments\runs\<ID>\<file>
  }
  Log "$id scaricata: $((Get-ChildItem $dest -File).Count) file"
}

# Hash e log della preparazione del corpus ridotto
$hashDir = Join-Path $repo "experiments\data_hashes"
New-Item -ItemType Directory -Force $hashDir | Out-Null
if (Test-Path (Join-Path $hashDir "mini_200m")) { Log "STOP: experiments\data_hashes\mini_200m esiste gia'"; exit 4 }
Get-Vol "/hashes/mini_200m" $hashDir          # -> experiments\data_hashes\mini_200m\...

# Log del client e script di lancio (anche i due tentativi falliti), per il registro
$launchDest = Join-Path $runsDir "_launch_20261128"
New-Item -ItemType Directory -Force $launchDest | Out-Null
$known = @("step3_prepare.ps1","step3_prepare.log","step3_prepare.out","step3_prepare.err","step3_app_list_before.json",
           "step4_pilots.ps1","step4_pilots.log","step4_app_list_before.json","step5_download.ps1") +
         ($ids | ForEach-Object { "$_.out"; "$_.err" })
foreach ($f in $known) { Copy-Item (Join-Path $PSScriptRoot $f) $launchDest }
Copy-Item -Recurse (Join-Path $PSScriptRoot "failed_1"), (Join-Path $PSScriptRoot "failed_2") $launchDest

# Costi reali dal conto Modal (sola lettura), per il registro
$ErrorActionPreference = "Continue"
py -m modal billing report --start 2026-11-28 --resolution h --show-resources --json 2>&1 | Out-File (Join-Path $launchDest "billing_report_hourly.json") -Encoding utf8
py -m modal app list --json 2>&1 | Out-File (Join-Path $launchDest "app_list_after.json") -Encoding utf8
$ErrorActionPreference = "Stop"

# Nessun checkpoint deve finire nel repo
$heavy = Get-ChildItem -Recurse -File experiments | Where-Object { $_.Extension -in ".pt", ".bin" }
if ($heavy) { Log "STOP: trovati file pesanti: $($heavy.FullName -join ', ')"; exit 5 }

git checkout -b exp/lr-pilot-evidence
git add experiments/runs experiments/data_hashes
git commit -m "Evidence: LR pilot PILOT-LR-k{0.5,1,1.5,2,3}-s1337 and mini_200m hashes (no checkpoints)"
git push -u origin exp/lr-pilot-evidence
if ($LASTEXITCODE -ne 0) { Log "STOP: push fallito"; exit 6 }
Log "Fatto: branch exp/lr-pilot-evidence caricato $(Get-Date -Format o)"
git checkout main
Write-Host "Finito. Avvisa Claude."
