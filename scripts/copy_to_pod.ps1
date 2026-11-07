<#
Copy everything needed for training to a RunPod pod (or any Linux machine with SSH).

What is copied (~22 GB, almost all of it tiles):
  - the repo code (detection/, tests/, configs, README) - also on GitHub, but the pod needs no git credentials this way
  - third_party/DEIM (not in git) + the cached HGNetV2 backbone weights
  - outputs/deim_dfine_s_kios_32e/best_stg1.pth (starting checkpoint)
  - data/tiles_all/ (train_all.json, val.json, images/train, images/train_ir, images/val)
Not copied: data/raw (full frames, only needed for evaluation, which runs locally).

The files are streamed as one tar archive over SSH: same transport as scp, but much faster than
`scp -r` for 100k+ small files. Needs the pod's PUBLIC IP + exposed TCP port for SSH (RunPod:
"Connect" -> "SSH over exposed TCP"); the ssh.runpod.io proxy does not support copying.

Usage (from the repo root, in PowerShell):
  .\scripts\copy_to_pod.ps1 -PodHost 213.173.108.12 -Port 17445
  .\scripts\copy_to_pod.ps1 -PodHost 213.173.108.12 -Port 17445 -Key $HOME\.ssh\id_rsa -SkipTiles   # code + weights only

Then on the pod:
  cd /workspace/Drone_Secret_Project
  pip install -r third_party/DEIM/requirements.txt -r detection/requirements.txt
  python third_party/DEIM/train.py -c detection/configs/deim/deim_dfine_s_all_gpu.yml --use-amp --seed 0 -t outputs/deim_dfine_s_kios_32e/best_stg1.pth
#>
param(
    [Parameter(Mandatory = $true)][string]$PodHost,
    [Parameter(Mandatory = $true)][int]$Port,
    [string]$Key = "$HOME\.ssh\id_ed25519",
    [string]$User = "root",
    [string]$Dest = "/workspace/Drone_Secret_Project",
    [switch]$SkipTiles
)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

$ssh = "ssh -p $Port -i `"$Key`" -o StrictHostKeyChecking=accept-new $User@$PodHost"

$code = @("detection", "tests", "scripts", "README.md", ".gitignore",
          "third_party/DEIM", "third_party/RT-DETR-main/D-FINE/weight/hgnetv2",
          "outputs/deim_dfine_s_kios_32e/best_stg1.pth")
$tiles = @("data/tiles_all/train_all.json", "data/tiles_all/val.json",
           "data/tiles_all/images/train", "data/tiles_all/images/train_ir", "data/tiles_all/images/val")

foreach ($p in $code + $(if ($SkipTiles) { @() } else { $tiles })) {
    if (-not (Test-Path $p)) { throw "missing: $p (run the data steps in the README first)" }
}

function Send-Paths([string[]]$paths, [string]$label) {
    Write-Host "copying $label ..."
    $list = ($paths | ForEach-Object { "`"$_`"" }) -join " "
    # cmd pipe: Windows PowerShell 5.1 would corrupt binary data in its own pipeline
    cmd /c "tar -cf - --exclude=__pycache__ --exclude=.git $list | $ssh `"mkdir -p $Dest && tar -xf - -C $Dest`""
    if ($LASTEXITCODE -ne 0) { throw "copying $label failed (exit $LASTEXITCODE)" }
}

Send-Paths $code "code, DEIM and weights"
if (-not $SkipTiles) {
    Send-Paths $tiles "tiles (~22 GB, this takes a while)"
    $local = (Get-ChildItem data/tiles_all/images -Recurse -File -Filter *.jpg | Measure-Object).Count
    $remote = (cmd /c "$ssh `"find $Dest/data/tiles_all/images -type f -name '*.jpg' | wc -l`"").Trim()
    Write-Host "tiles: $local local, $remote on the pod"
    if ("$local" -ne "$remote") { throw "tile counts differ: run the script again" }
}
Write-Host "done. On the pod: cd $Dest  (see the comment at the top of this script for the next commands)"
