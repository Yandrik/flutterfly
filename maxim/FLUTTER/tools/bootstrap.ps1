# Windows x64 launcher. Run as normal user; installers may request elevation.
[CmdletBinding()]
param(
    [ValidateSet('Observatory','Study','Discover','Benchmark')][string]$Task = 'Observatory',
    [ValidateSet('Structural','Polar','Peer','Cohesion','Extended','Basic','Reference','Unified','Development')][string]$Study = 'Development',
    [string]$Seeds = '42,43,101',
    [ValidateRange(1,1000)][int]$Trials = 24,
    [ValidateRange(0,2147483647)][int]$SearchSeed = 701,
    [ValidateSet('vary','fixed')][string]$SeedPolicy = 'vary',
    [ValidateSet('wide','focused','genome','both')][string]$Exploration = 'wide',
    [ValidateRange(1,20)][int]$Repeat = 3,
    [ValidateSet('1','3')][int]$BenchmarkWorlds = 1,
    [string]$BenchmarkModes = 'headless,packed-stream,full-layout,profile',
    [ValidateRange(0,100000)][int]$BenchmarkWarmup = 96,
    [string]$BenchmarkConfig = '',
    [string]$BenchmarkCandidate = '',
    [switch]$BenchmarkCheckpointCheck,
    [ValidateSet('8','16','32','64')][int]$HiddenSize = 16,
    [string]$Adapters = '',
    [ValidateRange(8,1024)][int]$Grid = 64,
    [ValidateRange(1,1000000)][int]$Initial = 256,
    [ValidateRange(1,1000000)][int]$Capacity = 3072,
    [ValidateRange(0,2147483647)][int]$Ticks = 0,
    [ValidateRange(1,2147483647)][int]$Every = 100,
    [ValidateRange(0,2147483647)][int]$Seed = 42,
    [ValidateSet('position','weight','none')][string]$Perturb = 'weight',
    [ValidateRange(1,65535)][int]$Port = 8000,
    [ValidateRange(0,200)][int]$Pressure = 0,
    [ValidateRange(0,200)][int]$Affinity = 0,
    [ValidateRange(0,200)][int]$Chemotaxis = 0,
    [ValidateRange(1,8)][int]$Reach = 3,
    [switch]$SetupOnly,
    [switch]$NoBrowser,
    [switch]$AutoStart,
    [switch]$RecordSnapshots,
    [switch]$LegacyStart
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
function Say([string]$Message) { Write-Host "`n== $Message ==" -ForegroundColor Cyan }
function Refresh-Path {
    $cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
    $env:Path = (@($env:Path, [Environment]::GetEnvironmentVariable('Path','Machine'), [Environment]::GetEnvironmentVariable('Path','User'), (Join-Path $cargoHome 'bin')) -join ';')
}
function Require-Command([string]$Name) {
    $cmd = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $cmd) { throw "Cannot find $Name. Restart the launcher after installation." }
    return $cmd.Source
}
function Run-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed (exit $LASTEXITCODE). See the error above." }
}
function Install-Package([string]$Id, [string]$Override = '') {
    $winget = Get-Command winget.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $winget) { throw "WinGet is unavailable. Install/update Microsoft App Installer from https://aka.ms/getwinget or install the prerequisites listed in README.md, then rerun." }
    $a = @('install','--id',$Id,'--exact','--source','winget','--accept-package-agreements','--accept-source-agreements')
    if ($Override) { $a += @('--override',$Override) }
    Say "Installing $Id (installer or UAC prompts may appear)"
    & $winget.Source @a
    $code = $LASTEXITCODE
    if ($code -eq 3010 -or $code -eq 1641) { throw 'Installation requires a Windows restart. Restart and rerun Start-FLUTTER.cmd.' }
    if ($code -ne 0) { throw "WinGet installation of $Id returned $code. See the installer output; complete the installation or restart if requested, then rerun." }
    Refresh-Path
}
function Find-MSVC {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $p = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
        if ($p) { return $p.Trim() }
    }
    return $null
}
function Find-SDK {
    $roots = @((Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10'))
    $key = Get-ItemProperty -Path 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots' -ErrorAction SilentlyContinue
    if ($key -and $key.KitsRoot10) { $roots += $key.KitsRoot10 }
    foreach ($root in $roots) {
        if (Get-ChildItem -Path (Join-Path $root 'Lib\*\um\x64\kernel32.lib') -ErrorAction SilentlyContinue | Select-Object -First 1) { return $true }
    }
    return $false
}
function Find-Python {
    # Ask real interpreters for their path; do not launch Windows Store aliases.
    $candidates = @()
    $py = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($py) { $candidates += @{exe=$py.Source; prefix=@('-3')} }
    $python = Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($python -and $python.Source -notlike '*\Microsoft\WindowsApps\*') { $candidates += @{exe=$python.Source; prefix=@()} }
    $bases = @((Join-Path $env:LOCALAPPDATA 'Programs\Python'), $env:ProgramFiles, ${env:ProgramFiles(x86)})
    foreach ($base in $bases) {
        foreach ($dir in (Get-ChildItem -LiteralPath $base -Directory -Filter 'Python3*' -ErrorAction SilentlyContinue)) {
            $p = Join-Path $dir.FullName 'python.exe'
            if (Test-Path -LiteralPath $p) { $candidates += @{exe=$p; prefix=@()} }
        }
    }
    foreach ($c in $candidates) {
        $prefix = $c.prefix
        try { $result = & $c.exe @prefix -c 'import sys; assert sys.version_info >= (3, 9); print(sys.executable)' 2>$null } catch { continue }
        if ($LASTEXITCODE -eq 0 -and $result) {
            $p = @($result)[-1].Trim()
            if (Test-Path -LiteralPath $p -PathType Leaf) { return $p }
        }
    }
    return $null
}
try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw 'This onboarding script targets native x64 Windows 10/11 PowerShell. Use the manual README for other architectures.' }
    if (-not (Test-Path -LiteralPath 'Cargo.toml')) { throw 'Extract the complete ZIP before starting.' }
    if ($PSBoundParameters.ContainsKey('Initial') -and $PSBoundParameters.ContainsKey('Capacity') -and $Initial -gt $Capacity) { throw 'Initial must not exceed Capacity.' }
    if ($Adapters -and (($Task -eq 'Observatory' -and $Adapters -notmatch '^\d+,\d+,\d+$') -or ($Task -ne 'Observatory' -and $Adapters -notmatch '^\d+(,\d+){0,2}$'))) { throw 'Adapter indices must be comma-separated (three for Observatory; one to three for batch tasks).' }
    Say 'Checking prerequisites (internet access needed for first setup)'
    Refresh-Path
    $vs = Find-MSVC
    $sdk = Find-SDK
    if (-not $vs -or -not $sdk) {
        # Repair an existing Build Tools installation via the official installer if necessary.
        $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        $buildTools = $null
        if (Test-Path -LiteralPath $vswhere) { $buildTools = & $vswhere -latest -products Microsoft.VisualStudio.Product.BuildTools -property installationPath | Select-Object -First 1 }
        if ($buildTools) {
            Say 'Adding C++ tools and Windows SDK to existing Build Tools'
            $installer = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\setup.exe'
            $modifyArgs = 'modify --installPath "' + $buildTools.Trim() + '" --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --norestart'
            $p = Start-Process -FilePath $installer -ArgumentList $modifyArgs -Verb RunAs -Wait -PassThru
            if ($p.ExitCode -ne 0) { throw "Visual Studio installer returned $($p.ExitCode). Restart if required or complete the C++ workload in Visual Studio Installer, then rerun." }
        } else {
            Install-Package 'Microsoft.VisualStudio.2022.BuildTools' '--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
        }
        if (-not (Find-MSVC) -or -not (Find-SDK)) { throw 'MSVC or Windows SDK still missing. Open Visual Studio Installer and complete Desktop development with C++, then rerun.' }
    } else { Write-Host "Reusing MSVC: $vs" }
    if (-not (Get-Command rustup.exe -ErrorAction SilentlyContinue)) {
        # Existing standalone cargo/rustc are supported if they target MSVC.
        $rustc = Get-Command rustc.exe -ErrorAction SilentlyContinue
        $cargo = Get-Command cargo.exe -ErrorAction SilentlyContinue
        $hostInfo = if ($rustc -and $cargo) { & $rustc.Source -vV } else { @() }
        if (-not ($hostInfo -match 'host: x86_64-pc-windows-msvc')) { Install-Package 'Rustlang.Rustup' }
    }
    Refresh-Path
    $rustup = Get-Command rustup.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $toolchain = @()
    if ($rustup) {
        $tc = 'stable-x86_64-pc-windows-msvc'
        $installed = & $rustup.Source toolchain list
        if (-not ($installed -match '^stable-x86_64-pc-windows-msvc(\s|$)')) { Run-Checked $rustup.Source @('toolchain','install',$tc,'--profile','minimal') }
        $toolchain = @("+$tc")
    }
    $cargoExe = Require-Command 'cargo.exe'
    Run-Checked $cargoExe ($toolchain + @('--version'))
    $pythonExe = Find-Python
    if (-not $pythonExe) { Install-Package 'Python.Python.3.14'; $pythonExe = Find-Python }
    if (-not $pythonExe) { throw 'Python 3.9+ not detected. Install Python from python.org and rerun.' }
    Write-Host "Python: $pythonExe"
    Say 'Validating source and building release engine'
    Run-Checked $pythonExe @('tests/run_reference.py')
    Run-Checked $cargoExe ($toolchain + @('test','--locked','--release','--target','x86_64-pc-windows-msvc','--target-dir','target'))
    Run-Checked $cargoExe ($toolchain + @('build','--locked','--release','--bin','flutter-wgpu','--target','x86_64-pc-windows-msvc','--target-dir','target'))
    if ($SetupOnly) { Say 'Setup and source tests complete'; exit 0 }
    $engine = Join-Path $Root 'target\x86_64-pc-windows-msvc\release\flutter-wgpu.exe'
    if (-not (Test-Path -LiteralPath $engine)) { throw "Release executable missing: $engine" }
    if ($Task -ne 'Observatory') {
        # Headless tasks are finite. Explicitly supplied values override task defaults.
        $taskTicks = if ($PSBoundParameters.ContainsKey('Ticks')) { $Ticks } elseif ($Task -eq 'Benchmark') { 4000 } else { 30000 }
        if ($taskTicks -lt 1) { throw 'Study, Discover and Benchmark require a finite positive tick count.' }
        $taskEvery = if ($PSBoundParameters.ContainsKey('Every')) { $Every } else { 200 }
        $script = @{Study='study.py'; Discover='discover.py'; Benchmark='benchmark.py'}[$Task]
        $taskArgs = @((Join-Path 'tools' $script),'--engine',$engine,'--ticks',"$taskTicks",'--every',"$taskEvery")
        foreach ($name in @('Grid','Initial','Capacity')) { if ($PSBoundParameters.ContainsKey($name)) { $taskArgs += @(('--'+$name.ToLowerInvariant()),([string]$PSBoundParameters[$name])) } }
        if ($Task -eq 'Study') {
            $taskArgs += @('--seeds',$Seeds)
            if ($Study -ne 'Basic') { $taskArgs += ('--'+$Study.ToLowerInvariant()) }
        } elseif ($Task -eq 'Discover') { $taskArgs += @('--trials',"$Trials",'--search-seed',"$SearchSeed",'--seed-policy',$SeedPolicy,'--exploration',$Exploration) }
        else {
            $taskArgs += @('--repeat',"$Repeat",'--worlds',"$BenchmarkWorlds",'--modes',$BenchmarkModes,'--warmup',"$BenchmarkWarmup")
            if ($PSBoundParameters.ContainsKey('HiddenSize')) { $taskArgs += @('--hidden-size',"$HiddenSize") }
            if ($BenchmarkConfig) { $taskArgs += @('--config',$BenchmarkConfig) }
            if ($BenchmarkCandidate) { $taskArgs += @('--candidate',$BenchmarkCandidate) }
            if ($BenchmarkCheckpointCheck) { $taskArgs += '--checkpoint-check' }
        }
        if ($Adapters) {
            if ($Task -eq 'Benchmark') { $taskArgs += @('--adapter',($Adapters.Split(',')[0])) }
            else { $taskArgs += @('--adapters',$Adapters) }
        }
        if ($PSBoundParameters.ContainsKey('Seed') -and $Task -ne 'Study') { $taskArgs += @('--seed',"$Seed") }
        Say "Running $Task (stop any active observatory first)"
        Run-Checked $pythonExe $taskArgs
        exit 0
    }
    Say 'Starting local simulation manager' 
    $argsForLauncher = @('tools/launch.py','--engine',$engine,'--port',"$Port")
    # Only forward explicitly bound overrides. Python owns the main template defaults.
    foreach ($name in @('Grid','Initial','Capacity','Ticks','Every','Seed','Perturb','Pressure','Affinity','Chemotaxis','Reach')) {
        if ($PSBoundParameters.ContainsKey($name)) {
            $argsForLauncher += @(('--' + $name.ToLowerInvariant()), ([string]$PSBoundParameters[$name]))
        }
    }
    if ($Adapters) { $argsForLauncher += @('--adapters',$Adapters) }
    if ($NoBrowser) { $argsForLauncher += '--no-browser' }
    if ($AutoStart) { $argsForLauncher += '--auto-start' }
    if ($LegacyStart) { $argsForLauncher += '--legacy-start' }
    if ($RecordSnapshots) { $argsForLauncher += '--record-snapshots' }
    & $pythonExe @argsForLauncher
    exit $LASTEXITCODE
} catch {
    Write-Host "`nFLUTTER: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host 'See README.md for recovery steps. No GPU drivers are installed automatically.'
    exit 1
}
