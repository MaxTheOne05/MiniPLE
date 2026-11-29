# Passo 3: preparazione del corpus ridotto mini_200m su Modal (solo CPU). Lancia:
#   powershell -ExecutionPolicy Bypass -File runs\_launch\step3_prepare.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"   # Modal stampa simboli Unicode: senza questo Python su Windows va in errore
$env:PYTHONUTF8 = "1"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$log = Join-Path $PSScriptRoot "step3_prepare.log"
function Log($m) { $m | Out-File $log -Append -Encoding utf8; Write-Host $m }
"start $(Get-Date -Format o)" | Out-File $log -Encoding utf8
$head = (git rev-parse HEAD).Trim()
if ($head -ne "9e55d824ba9763d532816bf5245cfeb3f94b425b") { Log "STOP: HEAD $head non e' 9e55d82"; exit 2 }
if (git status --porcelain) { Log "STOP: albero Git non pulito"; exit 2 }
Log "modal: $(py -m modal --version 2>&1)"
# Nessuna app miniple-runner deve essere ancora attiva (tentativi precedenti con --detach).
$ErrorActionPreference = "Continue"
$apps = py -m modal app list --json 2>&1 | Out-String
$ErrorActionPreference = "Stop"
$apps | Out-File (Join-Path $PSScriptRoot "step3_app_list_before.json") -Encoding utf8
try { $parsed = $apps | ConvertFrom-Json } catch { Log "STOP: non riesco a leggere 'modal app list --json'"; exit 3 }
$active = @($parsed | Where-Object { ($_ | ConvertTo-Json -Compress) -match "miniple-runner" -and ($_ | ConvertTo-Json -Compress) -notmatch "stopped" })
if ($active.Count -gt 0) { Log "STOP: app miniple-runner ancora attive: $($active | ConvertTo-Json -Compress)"; exit 4 }
Log "Nessuna app attiva. Preparazione di mini_200m in corso su Modal (CPU): lascia aperta la finestra."
$p = Start-Process py -NoNewWindow -Wait -PassThru `
  -ArgumentList "-m","modal","run","--detach","scripts/modal_miniple.py::prepare_data_cpu","--git-ref","9e55d824ba9763d532816bf5245cfeb3f94b425b","--data-subdir","mini_200m","--stage1-tokens","140000000","--decay-tokens","60000000","--mix-start-tokens","100000000" `
  -RedirectStandardOutput (Join-Path $PSScriptRoot "step3_prepare.out") -RedirectStandardError (Join-Path $PSScriptRoot "step3_prepare.err")
Log "exit $($p.ExitCode) end $(Get-Date -Format o)"
Write-Host "Finito con codice $($p.ExitCode). Avvisa Claude."
