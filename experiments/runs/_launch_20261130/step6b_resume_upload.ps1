# Passo 6b: ripresa del caricamento del corpus da 3B dopo l'interruzione di step6.
# I file locali sono gia' stati verificati da step6 (SHA256 tutti OK, log step6_upload_3b.log).
# Carica UN file alla volta, solo quelli assenti o di dimensione sbagliata sul volume, poi verifica.
# Lancia dalla cartella del progetto:
#   powershell -ExecutionPolicy Bypass -File runs\_launch\step6b_resume_upload.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$log = Join-Path $PSScriptRoot "step6b_resume_upload.log"
function Log($m) { $m | Out-File $log -Append -Encoding utf8; Write-Host $m }
"start $(Get-Date -Format o)" | Out-File $log -Encoding utf8

$expected = [ordered]@{
  "metadata.json"      = "72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a"
  "val_l2.bin"         = "cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8"
  "tokenizer.json"     = "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272"
  "decay_l3_qa.bin"    = "1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c"
  "decay_l3_style.bin" = "4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de"
  "decay_l2.bin"       = "138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007"
  "stage1_l2.bin"      = "9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454"
}
$dataDir = Join-Path $repo "data\ultrafineweb_3b"
$hashDir = Join-Path $repo "data\hashes_3b"

function Remote-Sizes($remoteDir) {
  # Dimensioni in byte dei file in $remoteDir sul volume (vuoto se la cartella non esiste).
  $ErrorActionPreference = "Continue"
  $raw = py -m modal volume ls miniple-workspace $remoteDir --json 2>&1 | Out-String
  $ErrorActionPreference = "Stop"
  $sizes = @{}
  try { $rows = $raw | ConvertFrom-Json } catch { return $sizes }
  foreach ($r in $rows) { $sizes[(Split-Path -Leaf $r.Filename)] = [int64]$r.Size }
  return $sizes
}

# 1. Stato attuale del volume
$remote = Remote-Sizes "/data/ultrafineweb_3b"
foreach ($f in $expected.Keys) {
  $local = (Get-Item (Join-Path $dataDir $f)).Length
  $r = if ($remote.ContainsKey($f)) { $remote[$f] } else { "assente" }
  Log "prima: $f locale=$local volume=$r"
}

# 2. Caricamento file per file (solo assenti o incompleti), con controllo della dimensione
foreach ($f in $expected.Keys) {
  $local = (Get-Item (Join-Path $dataDir $f)).Length
  $remote = Remote-Sizes "/data/ultrafineweb_3b"
  if ($remote.ContainsKey($f) -and $remote[$f] -eq $local) { Log "$f gia' completo sul volume"; continue }
  Log "carico $f ($local byte) $(Get-Date -Format o)"
  py -m modal volume put --force miniple-workspace (Join-Path $dataDir $f) "/data/ultrafineweb_3b/$f"
  if ($LASTEXITCODE -ne 0) { Log "STOP: caricamento di $f fallito"; exit 5 }
  $remote = Remote-Sizes "/data/ultrafineweb_3b"
  if (-not ($remote.ContainsKey($f) -and $remote[$f] -eq $local)) { Log "STOP: $f sul volume ha dimensione $($remote[$f]), attesa $local"; exit 5 }
  Log "$f caricato $(Get-Date -Format o)"
}

# 3. Cartella hashes
$rh = Remote-Sizes "/hashes"
foreach ($f in "data_hashes.txt","prep_env.txt","prep_git_sha.txt","prepare.log") {
  $local = (Get-Item (Join-Path $hashDir $f)).Length
  if ($rh.ContainsKey($f) -and $rh[$f] -eq $local) { Log "hashes/$f gia' presente"; continue }
  py -m modal volume put --force miniple-workspace (Join-Path $hashDir $f) "/hashes/$f"
  if ($LASTEXITCODE -ne 0) { Log "STOP: caricamento di hashes/$f fallito"; exit 5 }
  Log "hashes/$f caricato"
}

# 4. Verifica: dimensioni di tutti i file + SHA256 dei tre file piccoli riscaricati dal volume
$remote = Remote-Sizes "/data/ultrafineweb_3b"
$extra = $remote.Keys | Where-Object { $_ -notin $expected.Keys }
if ($extra) { Log "STOP: file inattesi sul volume: $($extra -join ', ')"; exit 6 }
foreach ($f in $expected.Keys) {
  $local = (Get-Item (Join-Path $dataDir $f)).Length
  if ($remote[$f] -ne $local) { Log "STOP: $f dimensione volume $($remote[$f]) != $local"; exit 6 }
}
$check = Join-Path $PSScriptRoot "step6_check"
if (Test-Path $check) { Remove-Item -Recurse -Force $check }
New-Item -ItemType Directory $check | Out-Null
foreach ($f in "metadata.json","val_l2.bin","tokenizer.json") {
  py -m modal volume get miniple-workspace "/data/ultrafineweb_3b/$f" $check
  $h = (Get-FileHash (Join-Path $check $f) -Algorithm SHA256).Hash.ToLower()
  Log "volume $f $h $(if ($h -eq $expected[$f]) {'OK'} else {'DIVERSO'})"
  if ($h -ne $expected[$f]) { Log "STOP: $f sul volume non corrisponde"; exit 6 }
}
Remove-Item -Recurse -Force $check
Log "Fatto: 7 file con dimensioni giuste, metadata/val/tokenizer con SHA256 giusti $(Get-Date -Format o)"
Write-Host "Finito. Avvisa Claude."
