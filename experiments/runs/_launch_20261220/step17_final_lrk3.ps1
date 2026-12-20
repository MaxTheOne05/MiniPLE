# Passo 17 (EXP13, PLAN.md §3.10): lancia A2M32v2-40lin-fullce-LRk3-s1337 (modello finale con k = 3)
# sull'account Modal indicato (A100, ~6.3 h, ~14 $).
# Prerequisiti: approvazione di Massimo; step16 finito con "Fatto"; HEAD = 8fbe215 (branch exp/exp13-final-lrk3);
# tag proposal-v5 e run/A2M32v2-40lin-fullce-LRk3-s1337 su 8fbe215 e caricati su GitHub.
# Lancia dalla cartella del progetto, sostituendo NOME_PROFILO:
#   powershell -ExecutionPolicy Bypass -File runs\_launch\step17_final_lrk3.ps1 -ModalProfile NOME_PROFILO
param([Parameter(Mandatory=$true)][string]$ModalProfile)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:MODAL_PROFILE = $ModalProfile
$env:MINIPLE_GPU = "A100-40GB"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$log = Join-Path $PSScriptRoot "step17_final_lrk3.log"
function Log($m) { $m | Out-File $log -Append -Encoding utf8; Write-Host $m }
"start $(Get-Date -Format o)" | Out-File $log -Encoding utf8
$ids = @("A2M32v2-40lin-fullce-LRk3-s1337")

# 0. Account
$cur = (py -m modal profile current 2>&1 | Out-String).Trim()
if ($cur -ne $ModalProfile) { Log "STOP: profilo attivo '$cur', atteso '$ModalProfile'"; exit 1 }
Log "profilo Modal: $cur; modal $(py -m modal --version 2>&1)"

# 1. Codice: albero pulito, HEAD = cebd20f, tag delle run su HEAD
$want = "8fbe215005a1e968cd2a32f48db87a7c4cd8f407"
$head = (git rev-parse HEAD).Trim()
if ($head -ne $want) { Log "STOP: HEAD $head, atteso $want (git fetch; git checkout exp/exp13-final-lrk3)"; exit 2 }
if (git status --porcelain) { Log "STOP: albero Git non pulito"; exit 2 }
foreach ($t in @("proposal-v5") + ($ids | ForEach-Object { "run/$_" })) {
  $c = (git rev-parse "$t^{commit}" 2>$null)
  if ($c -ne $head) { Log "STOP: il tag $t ($c) non punta a HEAD"; exit 2 }
}
Log "commit $head, tag OK"

# 2. Volume: corpus completo, cartelle delle run libere, nessuna app attiva
$ErrorActionPreference = "Continue"
$data = py -m modal volume ls miniple-workspace /data/ultrafineweb_3b --json 2>&1 | Out-String
$runs = py -m modal volume ls miniple-workspace /runs --json 2>&1 | Out-String
$apps = py -m modal app list --json 2>&1 | Out-String
$ErrorActionPreference = "Stop"
$sizes = @{}; foreach ($r in ($data | ConvertFrom-Json)) { $sizes[(Split-Path -Leaf $r.Filename)] = [int64]$r.Size }
$wantSizes = @{ "metadata.json"=2626; "stage1_l2.bin"=3000000002; "decay_l2.bin"=1802000002; "decay_l3_qa.bin"=602000002;
                "decay_l3_style.bin"=602000002; "val_l2.bin"=10000002; "tokenizer.json"=3865175 }
foreach ($f in $wantSizes.Keys) { if ($sizes[$f] -ne $wantSizes[$f]) { Log "STOP: /data/ultrafineweb_3b/$f ha dimensione $($sizes[$f])"; exit 3 } }
foreach ($id in $ids) { if ($runs -match [regex]::Escape($id)) { Log "STOP: /runs/$id esiste gia' sul volume"; exit 3 } }
$active = @(($apps | ConvertFrom-Json) | Where-Object { ($_ | ConvertTo-Json -Compress) -match "miniple-runner" -and ($_ | ConvertTo-Json -Compress) -notmatch "stopped" })
if ($active.Count -gt 0) { Log "STOP: app miniple-runner ancora attive"; exit 4 }
$apps | Out-File (Join-Path $PSScriptRoot "step17_app_list_before.json") -Encoding utf8

# 3. Lancio: da zero, corpus da 3B e budget di riferimento (predefiniti), benchmark completi.
#    Flag identici a runs/A2M32v2-40lin-fullce-LRk4-s1337/launch_env.json, salvo --lr / --muon-lr (k = 3).
$common = @("-m","modal","run","--detach","scripts/modal_miniple.py::run_and_harvest_gpu")
$argsF  = $common + @("--run-id","A2M32v2-40lin-fullce-LRk3-s1337","--git-ref","run/A2M32v2-40lin-fullce-LRk3-s1337",
                      "--seed","1337","--trunk-run-id","A2M32v2-40lin-fullce-LRk3-s1337","--lr","1.8e-3","--muon-lr","2.4e-3",
                      "--d-model","768","--n-heads","12","--n-kv-heads","3","--d-ff","3200","--ple-dim","32",
                      "--value-residual","--value-residual-per-head","--x0-residual","--unet-skip","--branch-scale",
                      "--sampled-softmax","off","--lr-decay-start-step","10986")
$procs = @()
foreach ($pair in @(,@("A2M32v2-40lin-fullce-LRk3-s1337",$argsF))) {
  $id = $pair[0]
  Log "lancio $id $(Get-Date -Format o): py $($pair[1] -join ' ')"
  $p = Start-Process py -NoNewWindow -PassThru -ArgumentList $pair[1] `
    -RedirectStandardOutput (Join-Path $PSScriptRoot "$id.out") -RedirectStandardError (Join-Path $PSScriptRoot "$id.err")
  $null = $p.Handle
  $procs += ,@($id, $p)
  Start-Sleep -Seconds 20
}
Write-Host "Run in corso (~6.3 h). Puoi chiudere la finestra: con --detach continuano, ma il log locale si interrompe."
foreach ($x in $procs) { $x[1] | Wait-Process; Log "$($x[0]) exit $($x[1].ExitCode) $(Get-Date -Format o)" }
Write-Host "Finito. Avvisa Claude."
