param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Plan','Preflight','Run','Status')]
    [string] $Action,
    [string] $Python = 'C:\Users\pepslab\venvs\user4\default\Scripts\python.exe',
    [string] $Root = 'runs/segformer/multiseed',
    [string] $Assets = 'runs/common_evaluation/validation_assets',
    [string] $NpzDir = 'data/multimodal/images',
    [string] $Masks = 'data/data_processed/masks',
    [string] $ValMasks = 'data/data_processed/masks',
    [string] $TestNpz,
    [string] $TestMasks,
    [string] $TestAnnotations,
    [switch] $Approved,
    [switch] $TestApproved,
    [switch] $DryRun
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$Root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Root)
$script = Join-Path $PSScriptRoot 'multiseed.py'
$opts = @('-B','-u',$script,$Action.ToLowerInvariant(),'--root',$Root,'--assets',$Assets,
          '--npz-dir',$NpzDir,'--masks',$Masks,'--val-masks',$ValMasks)
if ($Approved) { $opts += '--approved' }
if ($DryRun) { $opts += '--dry-run' }
if ($TestApproved) {
    if ($Action -ne 'Run' -or !$Approved -or !$TestNpz -or !$TestMasks -or !$TestAnnotations) {
        throw 'Test approval needs Run, Approved and all three Holdout paths.'
    }
    $opts += @('--test-approved','--test-npz',$TestNpz,'--test-masks',$TestMasks,'--test-annotations',$TestAnnotations)
}
if ($Action -in 'Preflight','Run') {
    $dir = Join-Path $Root 'launcher_logs'
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $log = Join-Path $dir ("{0}_{1}_{2}.log" -f $Action,[DateTime]::UtcNow.ToString('yyyyMMdd_HHmmssfff'),$PID)
    Write-Output "Log: $log"
    $ErrorActionPreference = 'Continue'
    & $Python @opts *> $log
    exit $LASTEXITCODE
}
& $Python @opts
exit $LASTEXITCODE
