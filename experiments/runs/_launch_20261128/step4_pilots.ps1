# Passo 4: le 5 prove brevi dell'LR su mini_200m (A100, in parallelo). Lancia:
#   powershell -ExecutionPolicy Bypass -File runs\_launch\step4_pilots.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:MINIPLE_GPU = "A100-40GB"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$log = Join-Path $PSScriptRoot "step4_pilots.log"
function Log($m) { $m | Out-File $log -Append -Encoding utf8; Write-Host $m }
"start $(Get-Date -Format o)" | Out-File $log -Encoding utf8
$commit = "9e55d824ba9763d532816bf5245cfeb3f94b425b"
$head = (git rev-parse HEAD).Trim()
if ($head -ne $commit) { Log "STOP: HEAD $head non e' 9e55d82"; exit 2 }
if (git status --porcelain) { Log "STOP: albero Git non pulito"; exit 2 }
# k, LR (AdamW) = 6e-4*k, MUON_LR = 8e-4*k  (PLAN.md §3.2, proposal-v2)
$runs = @(@("0.5","3e-4","4e-4"), @("1","6e-4","8e-4"), @("1.5","9e-4","1.2e-3"), @("2","1.2e-3","1.6e-3"), @("3","1.8e-3","2.4e-3"))
foreach ($r in $runs) {
  $tag = "run/PILOT-LR-k$($r[0])-s1337"
  $t = (git rev-parse "$tag^{commit}" 2>$null)
  if ($t -ne $commit) { Log "STOP: il tag $tag non punta a 9e55d82 ($t)"; exit 2 }
}
Log "modal: $(py -m modal --version 2>&1)"
$ErrorActionPreference = "Continue"
$apps = py -m modal app list --json 2>&1 | Out-String
$ErrorActionPreference = "Stop"
$apps | Out-File (Join-Path $PSScriptRoot "step4_app_list_before.json") -Encoding utf8
try { $parsed = $apps | ConvertFrom-Json } catch { Log "STOP: non riesco a leggere 'modal app list --json'"; exit 3 }
$active = @($parsed | Where-Object { ($_ | ConvertTo-Json -Compress) -match "miniple-runner" -and ($_ | ConvertTo-Json -Compress) -notmatch "stopped" })
if ($active.Count -gt 0) { Log "STOP: app miniple-runner ancora attive: $($active | ConvertTo-Json -Compress)"; exit 4 }
$procs = @()
foreach ($r in $runs) {
  $id = "PILOT-LR-k$($r[0])-s1337"
  $cmdArgs = @("-m","modal","run","--detach","scripts/modal_miniple.py::run_and_harvest_gpu",
            "--run-id",$id,"--git-ref","run/$id","--trunk-run-id",$id,"--data-subdir","mini_200m",
            "--stage1-tokens","140000000","--decay-tokens","60000000","--mix-start-tokens","100000000",
            "--lr",$r[1],"--muon-lr",$r[2],"--skip-benchmarks")
  Log "lancio $id (LR $($r[1]), MUON_LR $($r[2])) $(Get-Date -Format o)"
  $p = Start-Process py -NoNewWindow -PassThru -ArgumentList $cmdArgs `
    -RedirectStandardOutput (Join-Path $PSScriptRoot "$id.out") -RedirectStandardError (Join-Path $PSScriptRoot "$id.err")
  $null = $p.Handle   # senza questo, a fine attesa ExitCode resta vuoto
  $procs += $p
  Start-Sleep -Seconds 20
}
Log "5 prove lanciate: lascia aperta la finestra finche' non finiscono (log in runs\_launch)."
$procs | Wait-Process
foreach ($i in 0..4) { Log "PILOT-LR-k$($runs[$i][0])-s1337 exit $($procs[$i].ExitCode) $(Get-Date -Format o)" }
Write-Host "Finito. Avvisa Claude."
