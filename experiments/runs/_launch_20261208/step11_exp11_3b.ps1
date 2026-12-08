# Passo 11 (EXP11, PLAN.md §3.8): run completa CD-LRk4-s1337 di C0 con k = 4 sul corpus da 3B (A100, ~4.4 h, ~$9.6).
# Prerequisiti: approvazione di Massimo; branch docs/final-report a cc8e976; tag run/CD-LRk4-s1337 su cc8e976.
# Lancia dalla cartella del progetto:
#   powershell -ExecutionPolicy Bypass -File runs\_launch\step11_exp11_3b.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:MINIPLE_GPU = "A100-40GB"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$id = "CD-LRk4-s1337"
$log = Join-Path $PSScriptRoot "step11_exp11_3b.log"
function Log($m) { $m | Out-File $log -Append -Encoding utf8; Write-Host $m }
"start $(Get-Date -Format o)" | Out-File $log -Encoding utf8

# 1. Codice: main pulito e tag della run sul commit corrente
if ((git rev-parse HEAD).Trim() -ne "cc8e976e9a5f18c3c18eb07158081683568138e0") { Log "STOP: HEAD non e' cc8e976 (git checkout docs/final-report)"; exit 2 }
if (git status --porcelain) { Log "STOP: albero Git non pulito"; exit 2 }
$head = (git rev-parse HEAD).Trim()
$tag = (git rev-parse "run/$id^{commit}" 2>$null)
if ($tag -ne $head) { Log "STOP: il tag run/$id ($tag) non punta a HEAD ($head)"; exit 2 }
Log "commit $head, tag run/$id OK; modal: $(py -m modal --version 2>&1)"

# 2. Volume: corpus da 3B completo, nessuna cartella di run gia' usata, nessuna app attiva
$ErrorActionPreference = "Continue"
$data = py -m modal volume ls miniple-workspace /data/ultrafineweb_3b --json 2>&1 | Out-String
$runs = py -m modal volume ls miniple-workspace /runs --json 2>&1 | Out-String
$apps = py -m modal app list --json 2>&1 | Out-String
$ErrorActionPreference = "Stop"
$sizes = @{}; foreach ($r in ($data | ConvertFrom-Json)) { $sizes[(Split-Path -Leaf $r.Filename)] = [int64]$r.Size }
$want = @{ "metadata.json"=2626; "stage1_l2.bin"=3000000002; "decay_l2.bin"=1802000002; "decay_l3_qa.bin"=602000002;
           "decay_l3_style.bin"=602000002; "val_l2.bin"=10000002; "tokenizer.json"=3865175 }
foreach ($f in $want.Keys) { if ($sizes[$f] -ne $want[$f]) { Log "STOP: /data/ultrafineweb_3b/$f ha dimensione $($sizes[$f])"; exit 3 } }
if ($runs -match [regex]::Escape($id)) { Log "STOP: /runs/$id esiste gia' sul volume"; exit 3 }
$active = @(($apps | ConvertFrom-Json) | Where-Object { ($_ | ConvertTo-Json -Compress) -match "miniple-runner" -and ($_ | ConvertTo-Json -Compress) -notmatch "stopped" })
if ($active.Count -gt 0) { Log "STOP: app miniple-runner ancora attive"; exit 4 }
$apps | Out-File (Join-Path $PSScriptRoot "step11_app_list_before.json") -Encoding utf8

# 3. Lancio: da zero, corpus da 3B e budget di riferimento (predefiniti), benchmark completi
$cmdArgs = @("-m","modal","run","--detach","scripts/modal_miniple.py::run_and_harvest_gpu",
             "--run-id",$id,"--git-ref","run/$id","--trunk-run-id",$id,
             "--lr","2.4e-3","--muon-lr","3.2e-3")
Log "lancio $id (LR 2.4e-3, MUON_LR 3.2e-3, seed 1337) $(Get-Date -Format o)"
Write-Host "Run in corso (~4.4 h). Puoi chiudere la finestra: con --detach la run continua, ma il log locale si interrompe."
$p = Start-Process py -NoNewWindow -PassThru -ArgumentList $cmdArgs `
  -RedirectStandardOutput (Join-Path $PSScriptRoot "$id.out") -RedirectStandardError (Join-Path $PSScriptRoot "$id.err")
$null = $p.Handle
$p | Wait-Process
Log "$id exit $($p.ExitCode) $(Get-Date -Format o)"
Write-Host "Finito. Avvisa Claude."
