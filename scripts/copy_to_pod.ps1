<#
Copy everything needed for training to a RunPod pod (or any Linux machine with SSH).

What is copied (~29 GB, almost all of it tiles):
  - the repo code (detection/, tests/, configs, README) - also on GitHub, but the pod needs no git credentials this way
  - third_party/DEIM (not in git) + the cached HGNetV2 backbone weights
  - starting weights: COCO D-FINE-S (weights/), and if present locally kios_32e / all_gpu best_stg1,
    v4 epoch 4 (outputs/deim_dfine_s_v4_16e/checkpoint0004.pth, from Modal: modal volume get ...)
  - data/tiles_all/: train_all / val and train_mix_v4 / val_main_v4 lists + their tile folders
Not copied: data/raw (full frames, only needed for evaluation, which runs locally).

The files are streamed as tar archives over SSH: same transport as scp, but much faster than
`scp -r` for 100k+ small files. The tiles go over -Streams parallel connections (default 6):
a single SSH connection is limited by the latency to the pod, not by your upload speed. Needs the pod's PUBLIC IP + exposed TCP port for SSH (RunPod:
"Connect" -> "SSH over exposed TCP"); the ssh.runpod.io proxy does not support copying.

Usage (from the repo root, in PowerShell):
  .\scripts\copy_to_pod.ps1 -PodHost 213.173.108.12 -Port 17445
  .\scripts\copy_to_pod.ps1 -PodHost 213.173.108.12 -Port 17445 -Key $HOME\.ssh\id_rsa -SkipTiles   # code + weights only
  .\scripts\copy_to_pod.ps1 -PodHost <vultr ip> -Port 22 -Dest /root/Drone_Secret_Project           # Vultr (no /workspace)
  .\scripts\copy_to_pod.ps1 -PodHost 213.173.108.12 -Port 17445 -Weeds   # weed segmenter: agri code + data/agri/weed_set (2.5 GB)
  .\scripts\copy_to_pod.ps1 -PodHost 213.173.108.12 -Port 17445 -Symptoms   # disease classifier: agri code + data/agri/symptom_dataset (3.4 GB)

Then on the pod:
  cd /workspace/Drone_Secret_Project
  python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"
    # RTX 5090: needs sm_120 in the list, else: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  tmux new -s train 'bash scripts/pod_train.sh'
    # installs the requirements, trains, then stops the pod (finished, crashed or hung); see that script
#>
param(
    [Parameter(Mandatory = $true)][string]$PodHost,
    [Parameter(Mandatory = $true)][int]$Port,
    [string]$Key = "$HOME\.ssh\id_ed25519",
    [string]$User = "root",
    [string]$Dest = "/workspace/Drone_Secret_Project",
    [switch]$SkipTiles,
    [switch]$NoOldCheckpoints,     # don't send the kios / all_gpu / v4 starting checkpoints (~475 MB)
    [int]$Streams = 6,
    [switch]$Weeds,                # weed segmenter instead of the detector: agri code + data/agri/weed_set, no DEIM
    [switch]$Symptoms              # disease classifier: agri code + data/agri/symptom_dataset, no DEIM
)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root
$rootLen = "$root".TrimEnd('\').Length + 1

$ssh = "ssh -p $Port -i `"$Key`" -o StrictHostKeyChecking=accept-new $User@$PodHost"

$code = @("detection", "tests", "scripts", "patches", "README.md", ".gitignore",
          "third_party/DEIM", "third_party/RT-DETR-main/D-FINE/weight/hgnetv2",
          "weights/deim_dfine_hgnetv2_s_coco_120e.pth")
# lists of the old runs (train_all / val) and of v4-v6 (train_mix_v4 / val_main_v4, cleaned
# 2026-11-10 by detection.data.wisard_clean + drop_tiles) and every tile folder they use
$tileDirs = @("train", "train_ir", "train_airesq", "train_heridal", "train_nomad",
              "val", "val_airesq", "val_heridal", "val_nomad") | ForEach-Object { "data/tiles_all/images/$_" }
$tiles = @("data/tiles_all/train_all.json", "data/tiles_all/val.json",
           "data/tiles_all/train_mix_v4.json", "data/tiles_all/val_main_v4.json") + $tileDirs
if ($Weeds) {
    $code = @("agri", "scripts", "README.md", ".gitignore")
    $tileDirs = @("data/agri/weed_set")   # index.csv + one .npz per sample
    $tiles = $tileDirs
    $NoOldCheckpoints = $true
}
if ($Symptoms) {
    $code = @("agri", "scripts", "README.md", ".gitignore")
    $tileDirs = @("data/agri/symptom_dataset")   # manifest.csv + classes.csv + jpg per photo
    $tiles = $tileDirs
    $NoOldCheckpoints = $true
}
$ext = if ($Weeds) { "npz" } else { "jpg" }

# Starting checkpoints of later runs, copied when they exist locally (download them from the
# previous machine first), e.g. the epoch-0 best of the first all-data run for the low-LR fine-tune.
foreach ($ck in @("outputs/deim_dfine_s_kios_32e/best_stg1.pth", "outputs/deim_dfine_s_all_gpu/best_stg1.pth",
                  "outputs/deim_dfine_s_v4_16e/checkpoint0004.pth")) { if (-not $NoOldCheckpoints -and (Test-Path $ck)) { $code += $ck } }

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

# One SSH connection is limited by the round-trip time to the pod (~50 Mbit/s at 70 ms with
# Windows OpenSSH), not by the internet line. N connections at once give about N times that.
function Send-Parallel([string[]]$paths, [string]$label, [int]$n) {
    Write-Host "copying $label in $n parallel streams ..."
    $all = foreach ($p in $paths) {
        if (Test-Path $p -PathType Leaf) { Get-Item $p } else { Get-ChildItem $p -Recurse -File }
    }
    # Resume: skip files that are already on the pod with the same size (after a dropped
    # connection, only the missing files and the ones cut off mid-transfer are sent again).
    $remote = New-Object 'System.Collections.Generic.HashSet[string]'
    # text only, so PowerShell may run ssh itself (no cmd: it would mangle % and |)
    $listing = & ssh -p $Port -i $Key -o StrictHostKeyChecking=accept-new "$User@$PodHost" `
        "cd $Dest 2>/dev/null && find $($paths -join ' ') -type f -printf '%p|%s\n' 2>/dev/null"
    foreach ($line in $listing) { [void]$remote.Add($line) }
    $files = @(foreach ($f in $all) {
        $rel = $f.FullName.Substring($rootLen) -replace '\\', '/'
        if (-not $remote.Contains("$rel|$($f.Length)")) { $rel }
    })
    Write-Host "  $($all.Count - $files.Count) of $($all.Count) files already on the pod, sending $($files.Count)"
    if ($files.Count -eq 0) { return }
    $n = [Math]::Max(1, [Math]::Min($n, $files.Count))
    $tmp = Join-Path $env:TEMP "copy_to_pod_$PID"
    New-Item -ItemType Directory -Force $tmp | Out-Null
    $procs = for ($i = 0; $i -lt $n; $i++) {
        $chunk = for ($j = $i; $j -lt $files.Count; $j += $n) { $files[$j] }   # round robin: equal sizes
        $listFile = Join-Path $tmp "list$i.txt"
        [IO.File]::WriteAllText($listFile, (($chunk -join "`n") + "`n"))      # LF, no BOM
        $cmd = "tar -cf - -T `"$listFile`" | $ssh `"mkdir -p $Dest && tar -xf - -C $Dest`""
        Start-Process cmd -ArgumentList "/c", $cmd -NoNewWindow -PassThru
    }
    $procs | ForEach-Object { $null = $_.Handle }      # keep handles so ExitCode is readable
    $procs | Wait-Process
    Remove-Item -Recurse -Force $tmp
    $failed = @($procs | Where-Object { $_.ExitCode -ne 0 })
    if ($failed.Count) { throw "copying $label failed in $($failed.Count) of $n streams" }
}

Send-Paths $code "code, DEIM and weights"
if (-not $SkipTiles) {
    if ($Streams -gt 1) { Send-Parallel $tiles "tiles (~29 GB)" $Streams }
    else { Send-Paths $tiles "tiles (~29 GB, this takes a while)" }
    $local = ($tileDirs | ForEach-Object { Get-ChildItem $_ -Recurse -File -Filter "*.$ext" } | Measure-Object).Count
    $dirs = ($tileDirs | ForEach-Object { "$Dest/$_" }) -join " "
    $remote = (cmd /c "$ssh `"find $dirs -type f -name '*.$ext' | wc -l`"").Trim()
    Write-Host "tiles: $local local, $remote on the pod"
    if ("$local" -ne "$remote") { throw "tile counts differ: run the script again" }
}
Write-Host "done. On the pod: cd $Dest  (see the comment at the top of this script for the next commands)"
