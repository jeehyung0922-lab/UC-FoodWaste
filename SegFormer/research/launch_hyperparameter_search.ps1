param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Plan','Preflight','Run','Scheduled','Probe','ProbeWorker','Status')]
    [string] $Action,
    [string] $Python = 'C:\Users\pepslab\venvs\user4\default\Scripts\python.exe',
    [string] $Root = 'runs/segformer/hyperparameter_tuning',
    [string] $References = 'runs/segformer',
    [string] $NpzDir = 'data/multimodal/images',
    [string] $Split = 'SegFormer/data_split.csv',
    [string] $Masks = 'data/data_processed/masks',
    [string] $ValMasks = 'data/data_processed/masks',
    [switch] $Approved
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $repo
$Root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Root)
if ($Action -eq 'ProbeWorker') {
    $probe = Join-Path $Root ('ssh_probe_' + [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmss') + '.log')
    for ($i=0; $i -lt 12; $i++) {
        Add-Content -LiteralPath $probe -Value "$([DateTime]::UtcNow.ToString('o')) heartbeat $i"
        Start-Sleep -Seconds 5
    }
    Add-Content -LiteralPath $probe -Value 'completed'
    exit 0
}
if ($Action -in 'Scheduled','Probe') {
    if ($Action -eq 'Scheduled' -and -not $Approved) { throw 'Review preflight and pass -Approved.' }
    New-Item -ItemType Directory -Force -Path $Root | Out-Null
    $tag = if ($Action -eq 'Probe') { 'Probe' } else { 'Run' }
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $digest = [Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes("$identity|$Root".ToLowerInvariant()))
    $id = ([BitConverter]::ToString($digest) -replace '-', '').Substring(0,12)
    $taskName = "UC-FoodWaste-HPO-$tag-$id"
    $existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($existing -and $existing.State -eq 'Running') { throw "Already active: $taskName" }
    $child = if ($Action -eq 'Probe') { 'ProbeWorker' } else { 'Run' }
    $pairs = @{
        Action=$child; Python=$Python; Root=$Root; References=$References; NpzDir=$NpzDir;
        Split=$Split; Masks=$Masks; ValMasks=$ValMasks
    }
    $command = "& '" + $PSCommandPath.Replace("'","''") + "'"
    foreach ($key in $pairs.Keys) {
        $command += " -$key '" + $pairs[$key].Replace("'","''") + "'"
    }
    if ($Approved) { $command += ' -Approved' }
    $command += '; exit $LASTEXITCODE'
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
    $ps = Join-Path $env:SystemRoot 'System32/WindowsPowerShell/v1.0/powershell.exe'
    $taskAction = New-ScheduledTaskAction -Execute $ps -Argument "-NoProfile -NonInteractive -EncodedCommand $encoded" -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Seconds 0)
    Register-ScheduledTask -TaskName $taskName -Action $taskAction -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    Write-Output $taskName
    exit 0
}

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Python missing: $Python" }
$cli = Join-Path $PSScriptRoot 'hyperparameter_search.py'
$opts = @('-B','-u',$cli,$Action.ToLowerInvariant(),'--root',$Root,'--references',$References,
          '--npz-dir',$NpzDir,'--split',$Split,'--masks',$Masks,'--val-masks',$ValMasks)
if ($Action -eq 'Run') {
    if (-not $Approved) { throw 'Review preflight and pass -Approved.' }
    $opts += '--approved'
}
if ($Action -in 'Run','Preflight') {
    New-Item -ItemType Directory -Force -Path (Join-Path $Root 'launcher_logs') | Out-Null
    $log = Join-Path $Root ("launcher_logs/{0}_{1}_{2}.log" -f $Action,[DateTime]::UtcNow.ToString('yyyyMMdd_HHmmssfff'),$PID)
    Write-Output "Log: $log"
    # Python worker logs are also written separately by the orchestrator.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $Python @opts *> $log
    $code = $LASTEXITCODE
    $ErrorActionPreference = $previous
    exit $code
}
& $Python @opts
exit $LASTEXITCODE
