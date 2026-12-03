# Phase 9 · Final inference benchmark

**Status** Implementation and local verification. RTX 5090 Preflight and benchmark execution are pending.

## Protocol

Use all 30 final Phase 8-B checkpoints (RGB, Early Fusion and S-SSA, seeds 43–52), the original Freeze SHA-256 and Seal, and the existing Freeze verifier. A source hash mismatch stops execution. No Phase 8-B code, checkpoint, Threshold, Holdout result or Seal is regenerated. Only completed Holdout summary records are read. The performance-cost CSV joins all nine requested Holdout metrics by model and seed after checking each result against its completed status and report input hashes.

One server default Python process uses CUDA device 0 on the RTX 5090. A fixed CPU generator (seed 9009) produces a common synthetic tensor. The contiguous 3-channel and 19-channel prefixes for batches 1 and 2 are allocated on the GPU before measurement. Per seed the model starting position rotates, and the leading batch alternates. The full order is saved before measuring. The loader checks module paths, frozen checkpoint hashes, architecture, channel maps, parameter counts, and finite FP32 aligned logits. RGB/Early Fusion use the HF safetensors loader and S-SSA uses the strict dedicated loader. Preflight loads all 30 and runs both batch sizes with a CUDA Event sanity check.

The measured interval is the full model forward plus existing bilinear logits alignment to H512×W768. FP32 eval, inference mode, autocast disabled and IEEE FP32 matmul/cuDNN settings apply to every model. Disk I/O, host–device transfer, softmax and plotting are outside the interval. Legacy M01/M02 used the same forward/alignment boundary but batch 2 only, warm-up 3, 10 calls, and synchronized wall timing. Phase 9 uses warm-up 50 and 200 CUDA Event samples for each of 60 conditions, 12,000 in total. Phase 9 explicitly records precision settings and standardizes TF32 off. Treat numerical latency differences across these protocols descriptively.

[PyTorch CUDA FP32 precision controls](https://docs.pytorch.org/docs/main/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)

The calculated image processing time is mean batch ms / B. Throughput is 1000 × B / mean batch ms. This image processing time is an amortized batch figure. Peak allocated and reserved values after warm-up describe the PyTorch allocator, including model and already allocated inputs, and do not measure whole-device memory. GPU temperature, clocks, power, utilization and compute process snapshots are requested immediately before/after each condition outside the measured interval. Missing NVIDIA telemetry is recorded with the tool error. A quiet snapshot does not exclude interference within the interval. GPU settings and power limits remain under server administration.

Summaries use the ten checkpoint means, sample SD and unadjusted 95% t intervals. Paired t-tests, Holm across three contrasts per batch and signed Cohen dz are exploratory. Repeated calls and checkpoints share one physical GPU. Thermal state, clocks, other jobs and sequence can influence timing independently of seed; these results do not establish performance on other hardware. Complete GFLOPs and MACs are reported as N/A. No available coverage was established for Conv2D, Conv3D, CBAM, attention matrix products, decoder and logits alignment together.

## Server commands

```powershell
Set-Location 'C:\Users\pepslab\workspace\user4\UC-FoodWaste'
git switch experiment/sf-multimodal
git pull --ff-only origin experiment/sf-multimodal
$launch = '.\SegFormer\research\launch_inference_benchmark.ps1'
& $launch -Action Plan
& $launch -Action Preflight
if ($LASTEXITCODE -ne 0) { throw 'Phase 9 Preflight failed' }
Get-Content 'runs/segformer/inference_benchmark/preflight.json'
# After review and explicit execution approval
& $launch -Action Run
# In another terminal
& $launch -Action Status
```

If the launcher is blocked by PowerShell policy, use the existing Python directly without changing policy.

```powershell
$py = 'C:\Users\pepslab\venvs\user4\default\Scripts\python.exe'
$cli = 'SegFormer/research/inference_benchmark.py'
& $py -B -u $cli preflight
# After review and approval
& $py -B -u $cli run
& $py -B -u $cli status
```

The default root is `runs/segformer/inference_benchmark/`. The existing NumPy, SciPy, Matplotlib, PyTorch, Transformers and safetensors installations are reused. No packages are installed by the pipeline. Repeat `Run` after resolving a failure. An OS lock excludes a second benchmark on the same result directory. Completed condition files are reused only after checking the frozen identity, environment, sample count and payload SHA. Failure records are preserved. If the contract changes or a completed payload is corrupt, retain the directory and investigate before using a separate output root. CSV, JSON, Markdown and PNG files are published after all 60 conditions are validated. The server process runs in the foreground.

## Backup and download

Run the following on the server after both pipelines finish and their output directories stop changing. It writes an inventory plus a ZIP to a fresh folder. The archive contains original Multi-seed final and retained attempt checkpoints, maps, logs, Freeze and Seal, plans, failure records, reports, and Phase 9 outputs. The archives may contain private Phase 8-B assets and must remain outside Git/public storage.

```powershell
$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\pepslab\workspace\user4\UC-FoodWaste'
$base = (Resolve-Path 'runs/segformer').Path
$sources = @('multiseed', 'inference_benchmark')
$paths = @($sources | ForEach-Object { Join-Path $base $_ })
$files = @(Get-ChildItem -LiteralPath $paths -Recurse -File -Force)
$bytes = [int64](($files | Measure-Object Length -Sum).Sum)
$free = (Get-PSDrive -Name ([IO.Path]::GetPathRoot($base).Substring(0,1))).Free
if ($free -lt [Math]::Ceiling(1.20 * $bytes + 1GB)) { throw 'Insufficient backup disk space' }
$backup = Join-Path $base ('backup_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $backup | Out-Null
$inventory = @(foreach ($f in ($files | Sort-Object FullName)) {
    [pscustomobject]@{
        path = $f.FullName.Substring($base.Length + 1).Replace('\','/')
        bytes = $f.Length
        sha256 = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash
    }
})
$inventory | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $backup 'inventory.json') -Encoding UTF8
$zip = Join-Path $backup 'phase8b_phase9.zip'
& tar.exe -a -cf $zip -C $base @sources
if ($LASTEXITCODE -ne 0) { throw 'Archive creation failed' }
$entries = @(& tar.exe -tf $zip)
if ($LASTEXITCODE -ne 0 -or (Compare-Object @($inventory.path) @($entries | Where-Object { $_ -notmatch '/$' }))) {
    throw 'Archive listing differs from inventory'
}
$archiveHash = Get-FileHash -LiteralPath $zip -Algorithm SHA256
[pscustomobject]@{ archive_sha256 = $archiveHash.Hash; inventory_sha256 = (Get-FileHash -LiteralPath (Join-Path $backup 'inventory.json') -Algorithm SHA256).Hash; source_bytes = $bytes } |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $backup 'hashes.json') -Encoding UTF8
Get-Content -LiteralPath (Join-Path $backup 'hashes.json')
```

Download the ZIP and both JSON files through Remote SSH, via an authorized local transfer route. Use a fresh directory on the local PC with enough space for both ZIP and extracted files, and compare the hashes printed on the server with the transferred hash receipt.

```powershell
$ErrorActionPreference = 'Stop'
$backup = (Resolve-Path (Read-Host 'Local directory containing ZIP and both JSON files')).Path
$zip = Join-Path $backup 'phase8b_phase9.zip'
$inventoryPath = Join-Path $backup 'inventory.json'
$receipt = Get-Content -LiteralPath (Join-Path $backup 'hashes.json') -Raw | ConvertFrom-Json
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $receipt.archive_sha256 -or
    (Get-FileHash -LiteralPath $inventoryPath -Algorithm SHA256).Hash -ne $receipt.inventory_sha256) {
    throw 'Transfer hash mismatch'
}
$dst = Join-Path $backup 'verified'
if (Test-Path -LiteralPath $dst) { throw 'Destination already exists' }
$free = (Get-PSDrive -Name ([IO.Path]::GetPathRoot($backup).Substring(0,1))).Free
if ($free -lt [Math]::Ceiling(1.10 * $receipt.source_bytes)) { throw 'Insufficient extraction disk space' }
New-Item -ItemType Directory -Path $dst | Out-Null
& tar.exe -xf $zip -C $dst
if ($LASTEXITCODE -ne 0) { throw 'Archive extraction failed' }
$inventory = @(Get-Content -LiteralPath $inventoryPath -Raw | ConvertFrom-Json)
foreach ($r in $inventory) {
    $path = Join-Path $dst $r.path
    if ((Get-Item -LiteralPath $path).Length -ne $r.bytes -or
        (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $r.sha256) {
        throw "File mismatch: $($r.path)"
    }
}
if (@(Get-ChildItem -LiteralPath $dst -Recurse -File -Force).Count -ne $inventory.Count) { throw 'File count mismatch' }
Write-Output "Verified $($inventory.Count) files in $dst"
```
