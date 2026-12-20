# Passo 14 (EXP12, PLAN.md §3.9): lancia in parallelo CD-C0-s1339 e A2M32v2-40lin-fullce-LRk4-s1339
# sul NUOVO account Modal (A100, ~4.6 h e ~6.3 h, ~24 $ in tutto).
# Prerequisiti: approvazione di Massimo; step13 finito con "Fatto"; HEAD = cebd20f (branch exp/exp12-seed1339);
# tag proposal-v4, run/CD-C0-s1339 e run/A2M32v2-40lin-fullce-LRk4-s1339 su cebd20f e caricati su GitHub.
# Lancia dalla cartella del progetto, sostituendo NOME_PROFILO:
#   powershell -ExecutionPolicy Bypass -File runs\_launch\step14_seed1339.ps1 -ModalProfile NOME_PROFILO
param([Parameter(Mandatory=$true)][string]$ModalProfile)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:MODAL_PROFILE = $ModalProfile
$env:MINIPLE_GPU = "A100-40GB"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$log = Join-Path $PSScriptRoot "step14_seed1339.log"
function Log($m) { $m | Out-File $log -Append -Encoding utf8; Write-Host $m }
"start $(Get-Date -Format o)" | Out-File $log -Encoding utf8
$ids = @("CD-C0-s1339", "A2M32v2-40lin-fullce-LRk4-s1339")

# 0. Account
$cur = (py -m modal profile current 2>&1 | Out-String).Trim()
if ($cur -ne $ModalProfile) { Log "STOP: profilo attivo '$cur', atteso '$ModalProfile'"; exit 1 }
Log "profilo Modal: $cur; modal $(py -m modal --version 2>&1)"

# 1. Codice: albero pulito, HEAD = cebd20f, tag delle run su HEAD
$want = "cebd20f05f256f1b1c68c7092d5cc8942616a967"
$head = (git rev-parse HEAD).Trim()
if ($head -ne $want) { Log "STOP: HEAD $head, atteso $want (git fetch; git checkout exp/exp12-seed1339)"; exit 2 }
if (git status --porcelain) { Log "STOP: albero Git non pulito"; exit 2 }
foreach ($t in @("proposal-v4") + ($ids | ForEach-Object { "run/$_" })) {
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
$apps | Out-File (Join-Path $PSScriptRoot "step14_app_list_before.json") -Encoding utf8

# 3. Lancio in parallelo: da zero, corpus da 3B e budget di riferimento (predefiniti), benchmark completi.
#    Flag identici alle run s1338 (runs/*-s1338/launch_env.json), salvo il seed.
$common = @("-m","modal","run","--detach","scripts/modal_miniple.py::run_and_harvest_gpu")
$argsC0 = $common + @("--run-id","CD-C0-s1339","--git-ref","run/CD-C0-s1339","--seed","1339","--trunk-run-id","CD-C0-s1339")
$argsF  = $common + @("--run-id","A2M32v2-40lin-fullce-LRk4-s1339","--git-ref","run/A2M32v2-40lin-fullce-LRk4-s1339",
                      "--seed","1339","--trunk-run-id","A2M32v2-40lin-fullce-LRk4-s1339","--lr","2.4e-3","--muon-lr","3.2e-3",
                      "--d-model","768","--n-heads","12","--n-kv-heads","3","--d-ff","3200","--ple-dim","32",
                      "--value-residual","--value-residual-per-head","--x0-residual","--unet-skip","--branch-scale",
                      "--sampled-softmax","off","--lr-decay-start-step","10986")
$procs = @()
foreach ($pair in @(@("CD-C0-s1339",$argsC0), @("A2M32v2-40lin-fullce-LRk4-s1339",$argsF))) {
  $id = $pair[0]
  Log "lancio $id $(Get-Date -Format o): py $($pair[1] -join ' ')"
  $p = Start-Process py -NoNewWindow -PassThru -ArgumentList $pair[1] `
    -RedirectStandardOutput (Join-Path $PSScriptRoot "$id.out") -RedirectStandardError (Join-Path $PSScriptRoot "$id.err")
  $null = $p.Handle
  $procs += ,@($id, $p)
  Start-Sleep -Seconds 20
}
Write-Host "Run in corso (~4.6 h e ~6.3 h). Puoi chiudere la finestra: con --detach continuano, ma il log locale si interrompe."
foreach ($x in $procs) { $x[1] | Wait-Process; Log "$($x[0]) exit $($x[1].ExitCode) $(Get-Date -Format o)" }
Write-Host "Finito. Avvisa Claude."
