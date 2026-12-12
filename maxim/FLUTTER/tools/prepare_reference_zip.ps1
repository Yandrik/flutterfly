<#
Prepare a lightweight flutterfly source tree for sharing with a remote coding agent.

Default behavior is a dry run. The default candidates are named build/cache
directories. FLUTTER target artifacts and run archives require separate opt-ins.
Tracked paths and reparse points are always preserved. The examples assume the
current directory is maxim/FLUTTER; the script resolves the repository root itself.

  .\tools\prepare_reference_zip.ps1
  .\tools\prepare_reference_zip.ps1 -Apply
  .\tools\prepare_reference_zip.ps1 -Apply -IncludeRunData
  .\tools\prepare_reference_zip.ps1 -Apply -IncludeRunData -IncludeTargetArtifacts

Run-data and FLUTTER target-artifact removal are opt-in because they may contain
useful checkpoints, experiment outputs, and the pinned peer source snapshot.
#>
param(
    [switch]$Apply,
    [switch]$IncludeRunData,
    [switch]$IncludeTargetArtifacts
)

$ErrorActionPreference = 'Stop'
$flutterRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$repoRoot = [IO.Path]::GetFullPath((Join-Path $flutterRoot '..\..\'))
$repoPrefix = $repoRoot.TrimEnd('\') + '\'
$gitTop = (& git -C $repoRoot rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0) {
    throw 'Could not locate the flutterfly Git root. Run this from the original checkout.'
}
$gitTop = [IO.Path]::GetFullPath(($gitTop -join '').Trim()).TrimEnd('\')
if (-not [string]::Equals($gitTop, $repoRoot.TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase)) {
    throw "Unexpected Git root: $gitTop"
}

$relativeTargets = @(
    'maxim/FLUTTER/build',
    'maxim/FLUTTER/dist',
    'maxim/FLUTTER/node_modules',
    'maxim/FLUTTER/.venv',
    'maxim/FLUTTER/venv',
    'maxim/FLUTTER/.pytest_cache',
    'maxim/FLUTTER/.mypy_cache',
    'maxim/FLUTTER/.ruff_cache',
    'maxim/FLUTTER/coverage',
    'maxim/FLUTTER/__pycache__',
    'maxim/FLUTTER/tools/__pycache__',
    'maxim/FLUTTER/tests/__pycache__',
    'maxim/FLUTTER/studies/__pycache__',
    'yannik/target',
    'yannik/build',
    'yannik/dist',
    'yannik/node_modules',
    'yannik/.dart_tool',
    'yannik/.next',
    'yannik/.cache',
    'yannik_singlecell/target',
    'yannik_singlecell/build',
    'yannik_singlecell/dist',
    'yannik_singlecell/node_modules',
    'yannik_singlecell/.dart_tool',
    'yannik_singlecell/.next',
    'yannik_singlecell/.cache'
)
if ($IncludeRunData) {
    $relativeTargets += 'maxim/FLUTTER/runs'
}

function Test-NoReparsePointInPath([string]$FullPath) {
    if (-not $FullPath.StartsWith($repoPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing path outside the repository: $FullPath"
    }
    $relative = $FullPath.Substring($repoPrefix.Length)
    $current = $repoRoot
    foreach ($part in ($relative -split '[\\/]')) {
        if (-not $part) { continue }
        $current = Join-Path $current $part
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                return $false
            }
        }
    }
    return $true
}

# Cargo's target tree contains local builds and experiment outputs. Only inspect
# it when explicitly requested, and always preserve the immutable Yannik source
# snapshot required by reference/Cargo.toml.
$flutterTargetRelative = 'maxim/FLUTTER/target'
$flutterTarget = [IO.Path]::GetFullPath((Join-Path $repoRoot ($flutterTargetRelative -replace '/', '\')))
if ($IncludeTargetArtifacts) {
    if ((Test-Path -LiteralPath $flutterTarget) -and (Test-NoReparsePointInPath $flutterTarget)) {
        $pinnedPeerSource = [IO.Path]::GetFullPath((Join-Path $flutterTarget 'cb3da3b3f79be24d49d949da92ba81cbe825b712'))
        foreach ($child in (Get-ChildItem -LiteralPath $flutterTarget -Force)) {
            if ([string]::Equals($child.FullName, $pinnedPeerSource, [StringComparison]::OrdinalIgnoreCase)) {
                Write-Host "KEEP pinned peer source snapshot: $flutterTargetRelative/$($child.Name)"
                continue
            }
            $relativeTargets += $flutterTargetRelative + '/' + $child.Name
        }
    } elseif (Test-Path -LiteralPath $flutterTarget) {
        Write-Host "KEEP reparse-point path: $flutterTargetRelative"
    }
} elseif (Test-Path -LiteralPath $flutterTarget) {
    Write-Host "KEEP FLUTTER target artifacts: add -IncludeTargetArtifacts to preview/remove (pinned peer source is always preserved)."
}

$planned = 0
$removed = 0
foreach ($relative in $relativeTargets) {
    $fullPath = [IO.Path]::GetFullPath((Join-Path $repoRoot ($relative -replace '/', '\')))
    if (-not $fullPath.StartsWith($repoPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing path outside the repository: $fullPath"
    }
    if (-not (Test-Path -LiteralPath $fullPath)) {
        continue
    }
    if (-not (Test-NoReparsePointInPath $fullPath)) {
        Write-Host "KEEP reparse-point path: $relative"
        continue
    }

    $tracked = @(& git --literal-pathspecs -C $repoRoot ls-files -- $relative)
    if ($LASTEXITCODE -ne 0) {
        throw "Could not check tracked files for $relative"
    }
    if ($tracked.Count -gt 0) {
        Write-Host "KEEP tracked path: $relative"
        continue
    }

    $planned++
    if ($Apply) {
        Remove-Item -LiteralPath $fullPath -Recurse -Force
        $removed++
        Write-Host "REMOVED generated path: $relative"
    } else {
        Write-Host "WOULD REMOVE generated path: $relative"
    }
}

if ($Apply) {
    Write-Host "Finished: removed $removed path(s)."
} else {
    Write-Host "Dry run: $planned path(s) listed. Add -Apply to remove them."
    if (-not $IncludeRunData) {
        Write-Host 'Run archives were left out. Add -IncludeRunData to preview/remove maxim/FLUTTER/runs.'
    }
    if (-not $IncludeTargetArtifacts) {
        Write-Host 'FLUTTER target artifacts were left out. Add -IncludeTargetArtifacts to preview/remove them; the pinned peer source snapshot is always preserved.'
    }
}
