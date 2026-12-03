param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Plan','Preflight','Run','Status')]
    [string] $Action,
    [string] $Python = 'C:\Users\pepslab\venvs\user4\default\Scripts\python.exe',
    [string] $MultiSeed = 'runs/segformer/multiseed',
    [string] $Out = 'runs/segformer/inference_benchmark'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$script = Join-Path $PSScriptRoot 'inference_benchmark.py'
& $Python -B -u $script $Action.ToLowerInvariant() --multiseed $MultiSeed --out $Out
exit $LASTEXITCODE
