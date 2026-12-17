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
    [ValidateSet('Axum','Python','Auto')][string]$Server,
    [ValidateRange(0,65535)][int]$Port = 8000,
    [ValidateRange(0,200)][int]$Pressure = 0,
    [ValidateRange(0,200)][int]$Affinity = 0,
    [ValidateRange(0,200)][int]$Chemotaxis = 0,
    [ValidateRange(1,8)][int]$Reach = 3,
    [switch]$SetupOnly,
    [switch]$NoProvision,
    [switch]$Validate,
    [switch]$Rebuild,
    [switch]$NoBrowser,
    [switch]$AutoStart,
    [switch]$RecordSnapshots,
    [switch]$LegacyStart
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$script:RustToolchain = 'stable-x86_64-pc-windows-msvc'
$script:CargoTarget = 'x86_64-pc-windows-msvc'
$script:RustupExe = $null
$script:CargoExe = $null
$script:TargetDir = $null
$script:Engine = $null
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
function Invoke-Cargo([string[]]$Arguments) {
    if ($script:RustupExe) {
        & $script:RustupExe run $script:RustToolchain cargo @Arguments
    } else {
        & $script:CargoExe @Arguments
    }
    if ($LASTEXITCODE -ne 0) { throw "Cargo $($Arguments -join ' ') failed (exit $LASTEXITCODE). See the error above." }
}
function Set-BuildPaths {
    if ([string]::IsNullOrWhiteSpace($env:CARGO_TARGET_DIR)) {
        $script:TargetDir = Join-Path $Root 'target'
    } elseif ([IO.Path]::IsPathRooted($env:CARGO_TARGET_DIR)) {
        $script:TargetDir = [IO.Path]::GetFullPath($env:CARGO_TARGET_DIR)
    } else {
        $script:TargetDir = [IO.Path]::GetFullPath((Join-Path $Root $env:CARGO_TARGET_DIR))
    }
    $script:Engine = Join-Path $script:TargetDir (Join-Path $script:CargoTarget 'release\flutter-wgpu.exe')
}
function Ensure-Rust([bool]$AllowInstall) {
    Refresh-Path
    $rustup = Get-Command rustup.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($rustup) {
        $script:RustupExe = $rustup.Source
        $installed = @(& $script:RustupExe toolchain list)
        if (-not ($installed -match '^stable-x86_64-pc-windows-msvc(\s|$)')) {
            if (-not $AllowInstall) { throw "Rust toolchain $script:RustToolchain is missing. Run Start-FLUTTER.cmd -SetupOnly to install missing prerequisites." }
            Run-Checked $script:RustupExe @('toolchain','install',$script:RustToolchain,'--profile','minimal')
        }
        $targets = @(& $script:RustupExe target list --toolchain $script:RustToolchain --installed)
        if ($targets -notcontains $script:CargoTarget) {
            if (-not $AllowInstall) { throw "Rust target $script:CargoTarget is missing. Run Start-FLUTTER.cmd -SetupOnly to install missing prerequisites." }
            Run-Checked $script:RustupExe @('target','add','--toolchain',$script:RustToolchain,$script:CargoTarget)
        }
        Run-Checked $script:RustupExe @('run',$script:RustToolchain,'cargo','--version')
        Run-Checked $script:RustupExe @('run',$script:RustToolchain,'rustc','-Vv')
        Write-Host "Rust toolchain: $script:RustToolchain"
        return
    }

    $rustc = Get-Command rustc.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $cargo = Get-Command cargo.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $hostInfo = if ($rustc -and $cargo) { @(& $rustc.Source -vV) } else { @() }
    if ($hostInfo -notmatch 'host: x86_64-pc-windows-msvc') {
        if (-not $AllowInstall) { throw 'A native x86_64-pc-windows-msvc Rust toolchain is missing. Run Start-FLUTTER.cmd -SetupOnly to install missing prerequisites.' }
        Install-Package 'Rustlang.Rustup'
        Refresh-Path
        $rustup = Get-Command rustup.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $rustup) { throw 'Rustup was installed but is not available on PATH. Restart the launcher and rerun -SetupOnly.' }
        $script:RustupExe = $rustup.Source
        Ensure-Rust $AllowInstall
        return
    }
    $script:CargoExe = $cargo.Source
    Run-Checked $script:CargoExe @('--version')
    Run-Checked $rustc.Source @('-Vv')
    Write-Host 'Rust toolchain: standalone native MSVC toolchain'
}
function Ensure-BuildTools([bool]$AllowInstall) {
    $vs = Find-MSVC
    $sdk = Find-SDK
    if ($vs -and $sdk) { Write-Host "Reusing MSVC: $vs"; return }
    if (-not $AllowInstall) { throw 'MSVC Build Tools and the Windows SDK are required to build. Run Start-FLUTTER.cmd -SetupOnly to install missing prerequisites.' }

    # Repair an existing Build Tools installation via the official installer if necessary.
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $buildTools = $null
    if (Test-Path -LiteralPath $vswhere) { $buildTools = & $vswhere -latest -products Microsoft.VisualStudio.Product.BuildTools -property installationPath | Select-Object -First 1 }
    if (-not $vs -and $buildTools) {
        Say 'Adding C++ tools and Windows SDK to existing Build Tools'
        $installer = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\setup.exe'
        $modifyArgs = 'modify --installPath "' + $buildTools.Trim() + '" --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --norestart'
        $p = Start-Process -FilePath $installer -ArgumentList $modifyArgs -Verb RunAs -Wait -PassThru
        if ($p.ExitCode -ne 0) { throw "Visual Studio installer returned $($p.ExitCode). Restart if required or complete the C++ workload in Visual Studio Installer, then rerun." }
    } else {
        Install-Package 'Microsoft.VisualStudio.2022.BuildTools' '--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
    }
    if (-not (Find-MSVC) -or -not (Find-SDK)) { throw 'MSVC or Windows SDK still missing. Open Visual Studio Installer and complete Desktop development with C++, then rerun.' }
    Write-Host "Reusing MSVC: $(Find-MSVC)"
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
function Ensure-FFmpeg([string]$Python) {
    $ffmpeg = & $Python 'tools/ffmpeg_runtime.py' '--hardware-path' | Select-Object -First 1
    if (-not $ffmpeg -and -not $env:FLUTTER_FFMPEG) {
        try {
            Install-Package 'Gyan.FFmpeg'
            Refresh-Path
        } catch { Write-Warning "FFmpeg provisioning failed: $($_.Exception.Message). JPEG remains available." }
        $ffmpeg = & $Python 'tools/ffmpeg_runtime.py' '--hardware-path' | Select-Object -First 1
    }
    if (-not $ffmpeg) { $ffmpeg = & $Python 'tools/ffmpeg_runtime.py' | Select-Object -First 1 }
    if ($ffmpeg) {
        $env:FLUTTER_FFMPEG = $ffmpeg.Trim()
        Write-Host "FFmpeg: $env:FLUTTER_FFMPEG (hardware availability checked by manager)"
    } else { Write-Warning 'FFmpeg unavailable; live JPEG fallback. Install Gyan.FFmpeg or set FLUTTER_FFMPEG to a valid executable.' }
}

try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw 'This onboarding script targets native x64 Windows 10/11 PowerShell. Use the manual README for other architectures.' }
    if (-not (Test-Path -LiteralPath 'Cargo.toml')) { throw 'Extract the complete ZIP before starting.' }
    if ($PSBoundParameters.ContainsKey('Initial') -and $PSBoundParameters.ContainsKey('Capacity') -and $Initial -gt $Capacity) { throw 'Initial must not exceed Capacity.' }
    if ($Adapters -and (($Task -eq 'Observatory' -and $Adapters -notmatch '^\d+,\d+,\d+$') -or ($Task -ne 'Observatory' -and $Adapters -notmatch '^\d+(,\d+){0,2}$'))) { throw 'Adapter indices must be comma-separated (three for Observatory; one to three for batch tasks).' }
    $modeCount = @(@($SetupOnly,$Validate,$Rebuild) | Where-Object { [bool]$_ }).Count
    if ($modeCount -gt 1) { throw 'Choose only one of -SetupOnly, -Validate or -Rebuild.' }
    Set-BuildPaths
    $isSetup = [bool]$SetupOnly
    Say $(if ($isSetup) { 'Checking setup prerequisites (only missing prerequisites are installed)' } elseif ($Validate) { 'Checking validation prerequisites' } else { 'Checking launch prerequisites' })
    Refresh-Path
    $allowProvision = -not ($Validate -or $NoProvision)
    if ($allowProvision) { Ensure-BuildTools $true }
    elseif (-not (Find-MSVC) -or -not (Find-SDK)) { throw 'MSVC Build Tools and the Windows SDK are required to build. Run Start-FLUTTER.cmd -SetupOnly to install missing prerequisites.' }
    Ensure-Rust $allowProvision
    $pythonExe = Find-Python
    if (-not $pythonExe -and $allowProvision) { Install-Package 'Python.Python.3.14'; $pythonExe = Find-Python }
    if (-not $pythonExe) { throw 'Python 3.9+ not detected. Run Start-FLUTTER.cmd -SetupOnly to install missing prerequisites.' }
    Write-Host "Python: $pythonExe"
    if ($allowProvision -and ($isSetup -or $Task -eq 'Observatory')) { Ensure-FFmpeg $pythonExe }
    # Resolve the archived peer lock only on the first v0.65 launch.
    if ($script:RustupExe) { Run-Checked $pythonExe @('tools/foundation_lock.py',$script:RustupExe,'run',$script:RustToolchain,'cargo') }
    else { Run-Checked $pythonExe @('tools/foundation_lock.py',$script:CargoExe) }
    Write-Host "Cargo target: $script:CargoTarget; release profile; target directory: $script:TargetDir"

    if ($Validate) {
        Say 'Running portable validation suite'
        Run-Checked $pythonExe @('tests/run_reference.py')
        Say 'Running Rust unit tests'
        Invoke-Cargo @('test','--workspace','--locked','--release','--target',$script:CargoTarget,'--','--nocapture')
        Say 'Running native GPU regression tests sequentially'
        Invoke-Cargo @('test','--workspace','--locked','--release','--target',$script:CargoTarget,'--','--ignored','--nocapture','--test-threads=1')
        Say 'Portable and native validation complete'
        exit 0
    }

    if ($isSetup) {
        Say 'Building locked release engine'
        Invoke-Cargo @('build','--locked','--release','--workspace','--bins','--target',$script:CargoTarget)
        if (-not (Test-Path -LiteralPath $script:Engine)) { throw "Release executable missing after successful Cargo build: $script:Engine" }
        Write-Host "Release executable: $script:Engine"
        Say 'Setup and release build complete'
        exit 0
    }

    if ($Rebuild) {
        Say 'Rebuilding the application package; Cargo dependencies are retained'
        # Cargo's target-scoped clean does not match the configured target-dir on
        # some Cargo versions. Package+profile keeps dependencies and clears only
        # FLUTTER's release outputs across any legacy target subdirectory.
        Invoke-Cargo @('clean','--package','flutter-wgpu','--profile','release')
    }
    Say 'Checking Cargo freshness and building only when inputs require it'
    Invoke-Cargo @('build','--locked','--release','--workspace','--bins','--target',$script:CargoTarget)
    if (-not (Test-Path -LiteralPath $script:Engine)) { throw "Release executable missing after successful Cargo build: $script:Engine" }
    Write-Host "Release executable: $script:Engine"
    $engine = $script:Engine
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
    if ($Server) { $argsForLauncher += @('--server',$Server.ToLowerInvariant()) }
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
