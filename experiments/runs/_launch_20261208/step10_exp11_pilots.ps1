# Passo 10 (EXP11, PLAN.md §3.8): prove brevi di C0 con k = 3.5, 4, 5 su mini_200m (A100, in parallelo).
# Prerequisiti: branch docs/final-report a cc8e976; tag proposal-v3 e run/PILOT-LR-k{3.5,4,5}-s1337 su cc8e976.
# Lancia dalla cartella del progetto:
#   powershell -ExecutionPolicy Bypass -File runs\_launch\step10_exp11_pilots.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:MINIPLE_GPU = "A100-40GB"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$log = Join-Path $PSScriptRoot "step10_exp11_pilots.log"
function Log($m) { $m | Out-File $log -Append -Encoding utf8; Write-Host $m }
"start $(Get-Date -Format o)" | Out-File $log -Encoding utf8
$commit = "cc8e976e9a5f18c3c18eb07158081683568138e0"
$head = (git rev-parse HEAD).Trim()
if ($head -ne $commit) { Log "STOP: HEAD $head non e' cc8e976 (git checkout docs/final-report; git pull)"; exit 2 }
if (git status --porcelain) { Log "STOP: albero Git non pulito"; exit 2 }
$pv3 = (git rev-parse "proposal-v3^{commit}" 2>$null)
if ($pv3 -ne $commit) { Log "STOP: il tag proposal-v3 ($pv3) non punta a cc8e976"; exit 2 }
# k, LR (AdamW) = 6e-4*k, MUON_LR = 8e-4*k
$runs = @(@("3.5","2.1e-3","2.8e-3"), @("4","2.4e-3","3.2e-3"), @("5","3.0e-3","4.0e-3"))
foreach ($r in $runs) {
  $tag = "run/PILOT-LR-k$($r[0])-s1337"
  $t = (git rev-parse "$tag^{commit}" 2>$null)
  if ($t -ne $commit) { Log "STOP: il tag $tag non punta a cc8e976 ($t)"; exit 2 }
}
Log "modal: $(py -m modal --version 2>&1)"
$ErrorActionPreference = "Continue"
$apps = py -m modal app list --json 2>&1 | Out-String
$runsLs = py -m modal volume ls miniple-workspace /runs --json 2>&1 | Out-String
$ErrorActionPreference = "Stop"
$apps | Out-File (Join-Path $PSScriptRoot "step10_app_list_before.json") -Encoding utf8
try { $parsed = $apps | ConvertFrom-Json } catch { Log "STOP: non riesco a leggere 'modal app list --json'"; exit 3 }
$active = @($parsed | Where-Object { ($_ | ConvertTo-Json -Compress) -match "miniple-runner" -and ($_ | ConvertTo-Json -Compress) -notmatch "stopped" })
if ($active.Count -gt 0) { Log "STOP: app miniple-runner ancora attive"; exit 4 }
foreach ($r in $runs) { if ($runsLs -match [regex]::Escape("PILOT-LR-k$($r[0])-s1337")) { Log "STOP: /runs/PILOT-LR-k$($r[0])-s1337 esiste gia'"; exit 4 } }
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
  $null = $p.Handle
  $procs += $p
  Start-Sleep -Seconds 20
}
Log "3 prove lanciate: lascia aperta la finestra finche' non finiscono."
$procs | Wait-Process
foreach ($i in 0..2) { Log "PILOT-LR-k$($runs[$i][0])-s1337 exit $($procs[$i].ExitCode) $(Get-Date -Format o)" }
Write-Host "Finito. Avvisa Claude."
