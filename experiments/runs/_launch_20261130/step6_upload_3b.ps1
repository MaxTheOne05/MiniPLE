# Passo 6: verifica SHA256 del corpus da 3B scaricato dal Drive e lo carica sul volume Modal di Massimo.
# Prima di lanciare, mettere i file scaricati dal Drive in (cartelle ignorate da Git):
#   data\ultrafineweb_3b\  -> metadata.json, stage1_l2.bin, decay_l2.bin, decay_l3_qa.bin,
#                             decay_l3_style.bin, val_l2.bin, tokenizer.json
#   data\hashes_3b\        -> data_hashes.txt, prep_env.txt, prep_git_sha.txt, prepare.log
# Lancia dalla cartella del progetto:
#   powershell -ExecutionPolicy Bypass -File runs\_launch\step6_upload_3b.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$log = Join-Path $PSScriptRoot "step6_upload_3b.log"
function Log($m) { $m | Out-File $log -Append -Encoding utf8; Write-Host $m }
"start $(Get-Date -Format o)" | Out-File $log -Encoding utf8

# Hash attesi (experiments/DRIVE_AND_MODAL_MIGRATION.md; metadata = corpus di CD-C0-s1337)
$expected = [ordered]@{
  "metadata.json"      = "72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a"
  "stage1_l2.bin"      = "9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454"
  "decay_l2.bin"       = "138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007"
  "decay_l3_qa.bin"    = "1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c"
  "decay_l3_style.bin" = "4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de"
  "val_l2.bin"         = "cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8"
  "tokenizer.json"     = "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272"
}
$dataDir = Join-Path $repo "data\ultrafineweb_3b"
$hashDir = Join-Path $repo "data\hashes_3b"

# 1. Nessun file in piu' o in meno
$present = @(Get-ChildItem $dataDir -File | ForEach-Object Name)
$extra = $present | Where-Object { $_ -notin $expected.Keys }
$missing = $expected.Keys | Where-Object { $_ -notin $present }
if ($extra -or $missing) { Log "STOP: file mancanti [$($missing -join ', ')] o in piu' [$($extra -join ', ')] in $dataDir"; exit 2 }
foreach ($f in "data_hashes.txt","prep_env.txt","prep_git_sha.txt","prepare.log") {
  if (-not (Test-Path (Join-Path $hashDir $f))) { Log "STOP: manca $hashDir\$f"; exit 2 }
}

# 2. SHA256 locali, confrontati con la tabella e con hashes\data_hashes.txt del 22/11
$dh = Get-Content (Join-Path $hashDir "data_hashes.txt") -Raw
foreach ($f in $expected.Keys) {
  $h = (Get-FileHash (Join-Path $dataDir $f) -Algorithm SHA256).Hash.ToLower()
  $ok = ($h -eq $expected[$f]) -and ($dh -match $h)
  Log "$f $h $(if ($ok) {'OK'} else {'DIVERSO'})"
  if (-not $ok) { Log "STOP: hash di $f non corrisponde"; exit 3 }
}

# 3. Il volume non deve gia' contenere il corpus da 3B
$ErrorActionPreference = "Continue"
$ls = py -m modal volume ls miniple-workspace /data 2>&1 | Out-String
$ErrorActionPreference = "Stop"
Log "volume /data prima del caricamento:`n$ls"
if ($ls -match "ultrafineweb_3b") { Log "STOP: /data/ultrafineweb_3b esiste gia' sul volume"; exit 4 }

# 4. Caricamento (circa 6 GB)
Log "caricamento in corso $(Get-Date -Format o)"
py -m modal volume put miniple-workspace $dataDir /data/ultrafineweb_3b
if ($LASTEXITCODE -ne 0) { Log "STOP: caricamento del corpus fallito"; exit 5 }
foreach ($f in "data_hashes.txt","prep_env.txt","prep_git_sha.txt","prepare.log") {
  py -m modal volume put miniple-workspace (Join-Path $hashDir $f) "/hashes/$f"
  if ($LASTEXITCODE -ne 0) { Log "STOP: caricamento di hashes\$f fallito"; exit 5 }
}

# 5. Verifica dal volume: elenco file e SHA256 di metadata.json e val_l2.bin riscaricati
$check = Join-Path $PSScriptRoot "step6_check"
if (Test-Path $check) { Remove-Item -Recurse -Force $check }
New-Item -ItemType Directory $check | Out-Null
$ErrorActionPreference = "Continue"
$lsAfter = py -m modal volume ls miniple-workspace /data/ultrafineweb_3b 2>&1 | Out-String
$ErrorActionPreference = "Stop"
Log "volume /data/ultrafineweb_3b dopo il caricamento:`n$lsAfter"
foreach ($f in "metadata.json","val_l2.bin") {
  py -m modal volume get miniple-workspace "/data/ultrafineweb_3b/$f" $check
  $h = (Get-FileHash (Join-Path $check $f) -Algorithm SHA256).Hash.ToLower()
  Log "volume $f $h $(if ($h -eq $expected[$f]) {'OK'} else {'DIVERSO'})"
  if ($h -ne $expected[$f]) { Log "STOP: $f sul volume non corrisponde"; exit 6 }
}
Remove-Item -Recurse -Force $check
Log "Fatto: corpus da 3B caricato e verificato $(Get-Date -Format o)"
Write-Host "Finito. Avvisa Claude."
