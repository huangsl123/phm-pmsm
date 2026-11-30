# Run this script from PowerShell. It requests administrator rights itself.
# Scope: the C-drive cleanup explicitly confirmed on 2026-09-10.

$ErrorActionPreference = 'Continue'

function Test-IsAdministrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]$identity
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

if (-not (Test-IsAdministrator)) {
    $hostExe = (Get-Process -Id $PID).Path
    $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"")
    Start-Process -FilePath $hostExe -Verb RunAs -ArgumentList $arguments
    exit
}

$confirmation = Read-Host 'Type DELETE-CONFIRMED to perform the confirmed cleanup'
if ($confirmation -cne 'DELETE-CONFIRMED') {
    Write-Host 'Cancelled. Nothing was changed.'
    exit 1
}

$logPath = Join-Path $PSScriptRoot ("C_drive_cleanup_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
Start-Transcript -LiteralPath $logPath -Force

$removedBytes = [int64]0

function Get-LogicalBytes([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return [int64]0 }
    $item = Get-Item -LiteralPath $Path -Force
    if (-not $item.PSIsContainer) { return [int64]$item.Length }
    $sum = (Get-ChildItem -LiteralPath $Path -File -Recurse -Force -ErrorAction SilentlyContinue |
        Measure-Object -Property Length -Sum).Sum
    if ($null -eq $sum) { return [int64]0 }
    return [int64]$sum
}

function Remove-ExactItem([string]$Path, [string]$Label) {
    $fullPath = [IO.Path]::GetFullPath($Path).TrimEnd('\')
    $forbidden = @('C:', 'C:\Users', 'C:\Windows', 'C:\Program Files', 'C:\Program Files (x86)', 'C:\ProgramData')
    if ($fullPath -in $forbidden) { throw "Unsafe deletion target rejected: $fullPath" }
    if (-not (Test-Path -LiteralPath $fullPath)) {
        Write-Host "ABSENT  $Label  $fullPath"
        return
    }
    $bytes = Get-LogicalBytes $fullPath
    try {
        Remove-Item -LiteralPath $fullPath -Recurse -Force -ErrorAction Stop
        $script:removedBytes += $bytes
        Write-Host ("REMOVED {0:N2} GB  {1}  {2}" -f ($bytes / 1GB), $Label, $fullPath)
    }
    catch {
        Write-Warning "FAILED  $Label  $fullPath  $($_.Exception.Message)"
    }
}

function Clear-ExactDirectory([string]$Path, [string]$Label) {
    $fullPath = [IO.Path]::GetFullPath($Path).TrimEnd('\')
    $allowed = @(
        'C:\Users\黄诗琅\AppData\Local\Temp',
        'C:\adobeTemp',
        'C:\Windows\SoftwareDistribution\Download'
    )
    if ($fullPath -notin $allowed) { throw "Directory-content target rejected: $fullPath" }
    if (-not (Test-Path -LiteralPath $fullPath)) {
        Write-Host "ABSENT  $Label  $fullPath"
        return
    }
    $before = Get-LogicalBytes $fullPath
    foreach ($item in Get-ChildItem -LiteralPath $fullPath -Force -ErrorAction SilentlyContinue) {
        try { Remove-Item -LiteralPath $item.FullName -Recurse -Force -ErrorAction Stop }
        catch { Write-Warning "SKIPPED locked/denied item: $($item.FullName)" }
    }
    $after = Get-LogicalBytes $fullPath
    $freed = [math]::Max([int64]0, $before - $after)
    $script:removedBytes += $freed
    Write-Host ("CLEARED {0:N2} GB  {1}  {2}" -f ($freed / 1GB), $Label, $fullPath)
}

function Uninstall-MsiProduct([string]$ProductCode, [string]$Label) {
    Write-Host "UNINSTALLING  $Label  $ProductCode"
    $process = Start-Process -FilePath "$env:SystemRoot\System32\msiexec.exe" `
        -ArgumentList @('/x', $ProductCode, '/qn', '/norestart') -Wait -PassThru
    if ($process.ExitCode -in @(0, 1605, 3010)) {
        Write-Host "MSI RESULT $($process.ExitCode)  $Label"
    }
    else {
        Write-Warning "MSI FAILED with exit code $($process.ExitCode): $Label"
    }
}

Write-Host 'Close VS Code, Claude Code, Feishu/Lark, QQ, Tencent Video, AutoCAD and SOLIDWORKS Electrical if they are open.'
Read-Host 'Press Enter to continue'

# 1. Large crash dump.
Remove-ExactItem 'C:\Users\HuangShiLang\java_error_in_pycharm.hprof' 'PyCharm Java crash dump'

# 2. Keep only the four confirmed VS Code extension versions.
$extensionRoot = 'C:\Users\黄诗琅\.vscode\extensions'
$keepVersions = @(
    'openai.chatgpt-26.903.61454-win32-x64',
    'anthropic.claude-code-2.1.266-win32-x64',
    'myriad-dreamin.tinymist-0.15.8-win32-x64',
    'shd101wyy.markdown-preview-enhanced-0.8.35'
)
$extensionPattern = '^(openai\.chatgpt|anthropic\.claude-code|myriad-dreamin\.tinymist|shd101wyy\.markdown-preview-enhanced)-'
Get-ChildItem -LiteralPath $extensionRoot -Directory -Force -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match $extensionPattern -and $_.Name -notin $keepVersions } |
    ForEach-Object { Remove-ExactItem $_.FullName "Old VS Code extension $($_.Name)" }

$vsixRoot = 'C:\Users\黄诗琅\AppData\Roaming\Code\CachedExtensionVSIXs'
Get-ChildItem -LiteralPath $vsixRoot -File -Force -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match $extensionPattern -and $_.Name -notin $keepVersions } |
    ForEach-Object { Remove-ExactItem $_.FullName "Old cached VSIX $($_.Name)" }

# 3. Confirmed temporary files. Package-manager caches are intentionally untouched.
Clear-ExactDirectory 'C:\Users\黄诗琅\AppData\Local\Temp' 'Current-user temporary files'
Clear-ExactDirectory 'C:\adobeTemp' 'Adobe temporary files'

$updateServices = @('wuauserv', 'bits')
$previouslyRunning = @{}
foreach ($serviceName in $updateServices) {
    $service = Get-Service -Name $serviceName -ErrorAction SilentlyContinue
    $previouslyRunning[$serviceName] = ($service.Status -eq 'Running')
    if ($service.Status -eq 'Running') { Stop-Service -Name $serviceName -Force -ErrorAction Continue }
}
try {
    Clear-ExactDirectory 'C:\Windows\SoftwareDistribution\Download' 'Windows Update downloaded files'
}
finally {
    foreach ($serviceName in $updateServices) {
        if ($previouslyRunning[$serviceName]) { Start-Service -Name $serviceName -ErrorAction Continue }
    }
}

# 4. Update installers only; application caches remain except Tencent Video, as requested.
Remove-ExactItem 'C:\Users\黄诗琅\AppData\Roaming\LarkShell\update' 'Feishu/Lark update installers'
Remove-ExactItem 'C:\Users\黄诗琅\AppData\Local\bilibili-updater\installer.exe' 'Bilibili update installer'
Remove-ExactItem 'C:\Users\黄诗琅\AppData\Local\HuaweiCloud\LiveUpdateCloudSuite\full\11.2.6.300\HuaweiCloud_11.2.6.300_x64.exe' 'Huawei Cloud update installer'
Remove-ExactItem 'C:\Users\黄诗琅\AppData\Roaming\QQ\packages\full\QQ-9.9.19-35469-win64.exe' 'QQ update installer'

# 5. All located Tencent Video/QQLive data and program directories.
@(
    'C:\Users\黄诗琅\AppData\Local\Tencent\QQLive',
    'C:\Users\黄诗琅\AppData\Roaming\Tencent\QQLive',
    'C:\Users\HuangShiLang\AppData\Local\Tencent\QQLive',
    'C:\Users\HuangShiLang\AppData\Roaming\Tencent\QQLive',
    'C:\Program Files\Tencent\QQLive',
    'C:\Program Files (x86)\Tencent\QQLive',
    'C:\ProgramData\Tencent\QQLive'
) | ForEach-Object { Remove-ExactItem $_ 'Tencent Video/QQLive' }

# 6. WSL application and Windows optional feature. No Linux distribution was installed.
Uninstall-MsiProduct '{B637A6A6-5591-4503-AFD8-776164EB837A}' 'Windows Subsystem for Linux 2.6.3.0'
$wslFeature = Get-WindowsOptionalFeature -Online -FeatureName Microsoft-Windows-Subsystem-Linux -ErrorAction SilentlyContinue
if ($wslFeature.State -eq 'Enabled') {
    Disable-WindowsOptionalFeature -Online -FeatureName Microsoft-Windows-Subsystem-Linux -NoRestart
}

# 7. Remove AutoCAD 2023 and the confirmed Autodesk components.
$autodeskProducts = @(
    @{ Code = '{28B89EEF-6101-0804-2102-CF3F3A09B77D}'; Name = 'AutoCAD 2023 Simplified Chinese' },
    @{ Code = '{28B89EEF-6101-0804-5102-CF3F3A09B77D}'; Name = 'AutoCAD 2023 Shared Language Pack' },
    @{ Code = '{28B89EEF-6101-0000-4102-CF3F3A09B77D}'; Name = 'AutoCAD 2023 Shared' },
    @{ Code = '{E2B54F9E-FF26-47AE-9AE1-D7AFBC32DE0C}'; Name = 'Autodesk Inventor Interoperability 2023' },
    @{ Code = '{C4EFAB73-D98A-3676-A3F8-142FC78E0EF3}'; Name = 'Autodesk Interoperability Engine Manager' },
    @{ Code = '{21DE6405-91DE-4A69-A8FB-483847F702C6}'; Name = 'Autodesk Genuine Service' }
)
foreach ($product in $autodeskProducts) { Uninstall-MsiProduct $product.Code $product.Name }

$uninstallRoots = @(
    'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*'
)
$remainingAutodesk = Get-ItemProperty $uninstallRoots -ErrorAction SilentlyContinue |
    Where-Object { $_.DisplayName -match 'Autodesk|AutoCAD|Inventor' }
if ($remainingAutodesk) {
    Write-Warning 'Some Autodesk products remain registered; Autodesk leftover directories were preserved.'
    $remainingAutodesk | Select-Object DisplayName, DisplayVersion | Format-Table -AutoSize
}
else {
    @(
        'C:\Program Files\Autodesk',
        'C:\Program Files\Common Files\Autodesk Shared',
        'C:\Program Files (x86)\Common Files\Autodesk Shared',
        'C:\ProgramData\Autodesk',
        'C:\Users\黄诗琅\AppData\Local\Autodesk',
        'C:\Users\黄诗琅\AppData\Roaming\Autodesk',
        'C:\Users\HuangShiLang\AppData\Local\Autodesk',
        'C:\Users\HuangShiLang\AppData\Roaming\Autodesk'
    ) | ForEach-Object { Remove-ExactItem $_ 'Autodesk leftover' }
}

# 8. SQL Server instance used by SOLIDWORKS Electrical.
$sqlArp = 'C:\Program Files\Microsoft SQL Server\150\Setup Bootstrap\SQL2019\x64\SetupARP.exe'
if (Test-Path -LiteralPath $sqlArp) {
    Write-Host ''
    Write-Host 'SQL Server removal window will open.' -ForegroundColor Yellow
    Write-Host 'Choose Remove, select instance TEW_SQLEXPRESS, and select all instance features.' -ForegroundColor Yellow
    Start-Process -FilePath $sqlArp -Wait
}

$sqlService = Get-Service -Name 'MSSQL$TEW_SQLEXPRESS' -ErrorAction SilentlyContinue
if ($sqlService) {
    Write-Warning 'TEW_SQLEXPRESS still exists. SQL shared components and database files were preserved to avoid corrupting a live instance.'
}
else {
    $sqlProducts = @(
        '{5E366957-8D78-4BB5-A790-96F97A9766BD}',
        '{5825CDC4-4E99-4CF9-91FE-DB60C0E2F5EA}',
        '{31D27B41-A051-49D8-907A-62E0F4A2188C}',
        '{3E5195F5-ED93-4406-B149-F9F66F35E851}',
        '{2C33F4D4-E9A5-4DE1-ACFE-3A13464E6703}',
        '{D459615B-83B0-408F-8F39-6CC07C277BA6}',
        '{5E4344C9-8B97-4ED9-8760-57E221C240F4}',
        '{0FB552DD-543E-48E7-A6F4-2F8D82723C6A}',
        '{99B940D5-1A49-4B6C-B26C-6A88B2C061CA}',
        '{FD730873-33D1-4D1F-9AE0-E259586F8827}',
        '{619F0B6C-C802-422A-B4E5-294E61F68473}',
        '{DE5B7937-D5B5-4157-BC30-BB87F021CFF0}',
        '{814D5077-C93F-42E2-B875-717007C186B9}',
        '{FC8DC283-4A85-467F-8D0E-2FE4606DCCA1}',
        '{A8581199-F913-443B-B058-8E8BF317E71C}',
        '{6213D6CB-D258-47A3-B1A0-EE1E5C080DCF}',
        '{8DDAEBCA-4267-4E16-9FE0-D87F21D36891}',
        '{C7E6D4B7-CB10-4239-BA04-D9339B39D0BD}',
        '{28ED6838-D8E5-454C-A813-12C5EB447CAB}',
        '{228C3DC2-695E-4FC7-87E4-6A9CE905DA9B}',
        '{2129312E-5204-4F3A-9039-B6D34DBB00FB}',
        '{17DCED0E-5B27-453A-B2B4-E487B869B28A}',
        '{0E0F96AC-80DE-4400-A40C-429D63293651}',
        '{76EB75D2-CCF6-41A9-90B6-922DE9146276}',
        '{ADA823D7-2A3F-4FC6-96AC-C11656168D1E}'
    )
    foreach ($productCode in $sqlProducts) { Uninstall-MsiProduct $productCode "SQL component $productCode" }
    Remove-ExactItem 'C:\ProgramData\SOLIDWORKS Electrical\MSSQL15.TEW_SQLEXPRESS' 'SOLIDWORKS Electrical SQL instance data'
}

$disk = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='C:'"
Write-Host ''
Write-Host ("Logical bytes removed by direct file cleanup: {0:N2} GB" -f ($removedBytes / 1GB))
Write-Host ("C: free space now: {0:N2} GB" -f ($disk.FreeSpace / 1GB))
Write-Host "Log: $logPath"
Write-Host 'A restart is recommended after reviewing the log. This script does not restart automatically.'
Stop-Transcript
Read-Host 'Press Enter to close'
