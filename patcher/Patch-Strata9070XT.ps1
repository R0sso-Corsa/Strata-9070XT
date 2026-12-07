<#
.SYNOPSIS
    Auto-patches a Windows Strata Desktop / Terminal installation with RX 9070 / RX 9070 XT (gfx1201) optimized engines.

.DESCRIPTION
    Lets the user choose which model family to optimize (Inkling 2 Mini, Qwen4-35B-A3B, or Both),
    creates a signed-safe sibling *-local component package with verified SHA-256 hashes inside
    %LOCALAPPDATA%\Strata\components\shapes\<shape>\engine\, smoke-tests the patched binary against
    the user's local ROCm runtime, and pins it via shapes\<shape>\.updates\state.json.
    Official signed Strata packages remain untouched on disk for instant rollback via -Uninstall.

.EXAMPLE
    .\Patch-Strata9070XT.ps1

.EXAMPLE
    .\Patch-Strata9070XT.ps1 -Model Both

.EXAMPLE
    irm https://github.com/R0sso-Corsa/Strata-9070XT/releases/latest/download/Patch-Strata9070XT.ps1 | iex
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [ValidateSet('Inkling', 'Qwen4', 'Both')]
    [string]$Model,

    [switch]$Status,

    [switch]$Uninstall,

    [string]$Tag = 'latest',

    [string]$OfflineDir = '',

    [string]$ComponentsDir = '',

    [switch]$NoHipBlasLt,

    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }

$script:RepoSlug = 'R0sso-Corsa/Strata-9070XT'
$script:TargetMeta = @{
    'Inkling' = [ordered]@{
        Key         = 'Inkling'
        Shape       = 'inkling2'
        ComponentId = 'strata-inkling'
        DisplayName = 'Inkling 2 Mini (strata-inkling.exe)'
        ReplaceExe  = 'strata-inkling.exe'
        AssetName   = 'strata-inkling-rx9070-win64.zip'
    }
    'Qwen4'   = [ordered]@{
        Key         = 'Qwen4'
        Shape       = 'q4_lite'
        ComponentId = 'strata-q4-lite'
        DisplayName = 'Qwen4-35B-A3B (strata-q4-lite.exe)'
        ReplaceExe  = 'strata-q4-lite.exe'
        AssetName   = 'strata-q4-lite-rx9070-win64.zip'
    }
}

function Write-Info([string]$Msg) {
    Write-Host "[Strata-9070XT] $Msg" -ForegroundColor Cyan
}

function Write-Ok([string]$Msg) {
    Write-Host "[OK] $Msg" -ForegroundColor Green
}

function Write-WarnLine([string]$Msg) {
    Write-Host "[WARN] $Msg" -ForegroundColor Yellow
}

function Get-StrataComponentsRoot {
    if (-not [string]::IsNullOrWhiteSpace($ComponentsDir)) {
        return (Resolve-PathOrFull $ComponentsDir)
    }
    if (-not [string]::IsNullOrWhiteSpace($env:STRATA_COMPONENTS_DIR)) {
        return (Resolve-PathOrFull $env:STRATA_COMPONENTS_DIR)
    }
    if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        throw 'LOCALAPPDATA is not set. Pass -ComponentsDir explicitly.'
    }
    return (Join-Path $env:LOCALAPPDATA 'Strata\components')
}

function Resolve-PathOrFull([string]$PathValue) {
    return [System.IO.Path]::GetFullPath($PathValue)
}

function Get-FileSha256Lower([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Parse-VersionKey([string]$Ver) {
    $parts = @()
    foreach ($seg in ($Ver -split '[.\-+]')) {
        $n = 0
        if ([int]::TryParse($seg, [ref]$n)) { $parts += $n } else { $parts += 0 }
    }
    while ($parts.Count -lt 5) { $parts += 0 }
    return ,$parts
}

function Compare-VersionStrings([string]$A, [string]$B) {
    $ka = Parse-VersionKey $A
    $kb = Parse-VersionKey $B
    for ($i = 0; $i -lt 5; $i++) {
        if ($ka[$i] -gt $kb[$i]) { return 1 }
        if ($ka[$i] -lt $kb[$i]) { return -1 }
    }
    return 0
}

function Max-VersionString([string]$A, [string]$B) {
    if ((Compare-VersionStrings $A $B) -ge 0) { return $A }
    return $B
}

function Read-JsonFile([string]$Path) {
    $raw = [System.IO.File]::ReadAllText($Path, [System.Text.Encoding]::UTF8)
    $raw = $raw.TrimStart([char]0xFEFF)
    return ($raw | ConvertFrom-Json)
}

function Write-Utf8NoBom([string]$Path, [string]$Content) {
    $enc = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $enc)
}

function Invoke-DownloadFile([string]$Url, [string]$OutPath) {
    Write-Info "Downloading $(Split-Path -Leaf $OutPath)..."
    for ($try = 1; ; $try++) {
        try {
            $req = [Net.WebRequest]::Create($Url)
            $req.Timeout = 20000
            if ($req -is [Net.HttpWebRequest]) {
                $req.ReadWriteTimeout = 60000
                $req.UserAgent = 'Strata-9070XT-Patcher'
                $req.AllowAutoRedirect = $true
                if ([Net.WebRequest]::DefaultWebProxy) {
                    $req.Proxy = [Net.WebRequest]::DefaultWebProxy
                    $req.Proxy.Credentials = [Net.CredentialCache]::DefaultNetworkCredentials
                }
            }
            $resp = $req.GetResponse()
            try {
                $inStream = $resp.GetResponseStream()
                $fs = [System.IO.File]::Create($OutPath)
                try {
                    $buf = New-Object byte[] 1048576
                    while (($n = $inStream.Read($buf, 0, $buf.Length)) -gt 0) {
                        $fs.Write($buf, 0, $n)
                    }
                } finally {
                    $fs.Dispose()
                    $inStream.Dispose()
                }
            } finally {
                $resp.Dispose()
            }
            return
        } catch {
            if ($try -ge 2) { throw }
            Start-Sleep -Seconds 2
        }
    }
}

function Get-ManifestBaseUrl {
    if ($Tag -eq 'latest' -or [string]::IsNullOrWhiteSpace($Tag)) {
        return "https://github.com/$($script:RepoSlug)/releases/latest/download"
    }
    return "https://github.com/$($script:RepoSlug)/releases/download/$Tag"
}

function Test-EnvironmentPreflight {
    if (-not [Environment]::Is64BitOperatingSystem) {
        throw 'Strata RX 9070 XT patches require 64-bit Windows (windows-x86_64).'
    }

    if (-not [string]::IsNullOrWhiteSpace($env:STRATA_REQUIRE_SIGNED_COMPONENTS)) {
        $reqVal = $env:STRATA_REQUIRE_SIGNED_COMPONENTS.Trim().ToLowerInvariant()
        if ($reqVal -in @('1', 'true', 'yes', 'on')) {
            Write-WarnLine 'STRATA_REQUIRE_SIGNED_COMPONENTS=1 is set in your environment. Unsigned -local engine packages will be refused until you unset it.'
        }
    }

    $gpus = @()
    try {
        $gpus = @(Get-CimInstance -ClassName Win32_VideoController -ErrorAction SilentlyContinue)
    } catch { }
    $hasRx9070 = $false
    $gpuNames = @()
    foreach ($g in $gpus) {
        if ($g.Name) {
            $gpuNames += $g.Name
            if ($g.Name -match 'RX\s*9070|Radeon\s*AI\s*PRO\s*R9700') {
                $hasRx9070 = $true
            }
        }
    }
    if (-not $hasRx9070) {
        $summary = if ($gpuNames.Count -gt 0) { $gpuNames -join ', ' } else { 'none detected' }
        Write-WarnLine "No AMD Radeon RX 9070 / RX 9070 XT adapter detected ($summary)."
        if (-not $Force) {
            $ans = Read-Host 'Continue anyway? [y/N]'
            if ($ans -notin @('y', 'Y', 'yes', 'YES')) {
                throw 'Aborted by user (pass -Force to override GPU check).'
            }
        }
    }

    $running = @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ProcessName -in @('strata', 'strata-inkling', 'strata-q4-lite', 'strata-desktop')
    })
    if ($running.Count -gt 0 -and -not $Status) {
        $names = ($running | ForEach-Object { "$($_.ProcessName) (PID $($_.Id))" }) -join ', '
        Write-WarnLine "Strata processes currently running: $names"
        $doStop = $Force
        if (-not $Force) {
            $ans = Read-Host 'Close running Strata processes before patching/restoring? [Y/n]'
            if ([string]::IsNullOrWhiteSpace($ans) -or $ans -in @('y', 'Y', 'yes', 'YES')) {
                $doStop = $true
            } else {
                throw 'Close Strata Desktop / running engines before continuing.'
            }
        }
        if ($doStop) {
            foreach ($p in $running) {
                if ($PSCmdlet.ShouldProcess("$($p.ProcessName) (PID $($p.Id))", 'Stop process')) {
                    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
                }
            }
            Start-Sleep -Seconds 1
        }
    }
}

function Get-ShapeEngineDirectories([string]$ComponentsRoot, [string]$Shape) {
    $engRoot = Join-Path $ComponentsRoot "shapes\$Shape\engine"
    if (-not (Test-Path -LiteralPath $engRoot -PathType Container)) {
        return @()
    }
    return @(Get-ChildItem -LiteralPath $engRoot -Directory | Where-Object { -not $_.Name.StartsWith('.') })
}

function Get-PinnedFolder([string]$ComponentsRoot, [string]$Shape) {
    $statePath = Join-Path $ComponentsRoot "shapes\$Shape\.updates\state.json"
    if (-not (Test-Path -LiteralPath $statePath -PathType Leaf)) {
        return $null
    }
    try {
        $state = Read-JsonFile $statePath
        if ($state.engine -and $state.engine.pinned) {
            return [string]$state.engine.pinned
        }
    } catch { }
    return $null
}

function Set-PinnedFolder([string]$ComponentsRoot, [string]$Shape, [string]$FolderNameOrNull) {
    $updatesDir = Join-Path $ComponentsRoot "shapes\$Shape\.updates"
    $statePath = Join-Path $updatesDir 'state.json'
    New-Item -ItemType Directory -Force -Path $updatesDir | Out-Null

    $stateObj = @{}
    if (Test-Path -LiteralPath $statePath -PathType Leaf) {
        $backupPath = Join-Path $updatesDir 'state.json.bak-rx9070'
        if (-not (Test-Path -LiteralPath $backupPath)) {
            Copy-Item -LiteralPath $statePath -Destination $backupPath -Force
        }
        $rawObj = Read-JsonFile $statePath
        foreach ($prop in $rawObj.PSObject.Properties) {
            $stateObj[$prop.Name] = $prop.Value
        }
    } else {
        $stateObj['schema_version'] = 1
    }

    $engHash = @{}
    if ($stateObj.ContainsKey('engine') -and $null -ne $stateObj['engine']) {
        foreach ($prop in $stateObj['engine'].PSObject.Properties) {
            $engHash[$prop.Name] = $prop.Value
        }
    }
    if ([string]::IsNullOrWhiteSpace($FolderNameOrNull)) {
        $engHash.Remove('pinned') | Out-Null
    } else {
        $engHash['pinned'] = $FolderNameOrNull
    }
    $stateObj['engine'] = $engHash
    $json = ($stateObj | ConvertTo-Json -Depth 10) + "`n"
    Write-Utf8NoBom $statePath $json
}

function Get-LatestOfficialShapeFolder([string]$ComponentsRoot, [string]$Shape) {
    $dirs = Get-ShapeEngineDirectories $ComponentsRoot $Shape
    $candidates = @()
    foreach ($d in $dirs) {
        $manifestPath = Join-Path $d.FullName 'engine-component.json'
        if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) { continue }
        if ($d.Name.EndsWith('-local')) { continue }
        try {
            $m = Read-JsonFile $manifestPath
            if ($m.local -eq $true) { continue }
            if ($m.platform -ne 'windows-x86_64' -or $m.backend -ne 'hip') { continue }
            $candidates += [pscustomobject]@{
                Dir      = $d
                Manifest = $m
                Version  = [string]$m.version
            }
        } catch { }
    }
    if ($candidates.Count -eq 0) { return $null }
    return ($candidates | Sort-Object {
        $k = Parse-VersionKey $_.Version
        '{0:D6}.{1:D6}.{2:D6}.{3:D6}.{4:D6}' -f $k[0], $k[1], $k[2], $k[3], $k[4]
    } | Select-Object -Last 1)
}

function Get-LatestOfficialMainEngineDir([string]$ComponentsRoot) {
    $engRoot = Join-Path $ComponentsRoot 'engine'
    if (-not (Test-Path -LiteralPath $engRoot -PathType Container)) { return $null }
    $dirs = @(Get-ChildItem -LiteralPath $engRoot -Directory | Where-Object {
        -not $_.Name.StartsWith('.') -and -not $_.Name.EndsWith('-local') -and $_.Name -match 'windows-x86_64-hip'
    })
    $best = $null
    $bestKey = ''
    foreach ($d in $dirs) {
        $mPath = Join-Path $d.FullName 'engine-component.json'
        if (-not (Test-Path -LiteralPath $mPath -PathType Leaf)) { continue }
        try {
            $m = Read-JsonFile $mPath
            $k = Parse-VersionKey ([string]$m.version)
            $ks = '{0:D6}.{1:D6}.{2:D6}.{3:D6}.{4:D6}' -f $k[0], $k[1], $k[2], $k[3], $k[4]
            if ($ks -gt $bestKey) {
                $bestKey = $ks
                $best = $d.FullName
            }
        } catch { }
    }
    return $best
}

function Install-OfficialBasePackage([string]$ComponentsRoot, [string]$Shape, $ManifestTarget, [string]$TempRoot) {
    $url = [string]$ManifestTarget.official_base_url
    $sha = ([string]$ManifestTarget.official_base_sha256).ToLowerInvariant()
    $folderName = [string]$ManifestTarget.official_base_folder
    if ([string]::IsNullOrWhiteSpace($url) -or [string]::IsNullOrWhiteSpace($sha) -or [string]::IsNullOrWhiteSpace($folderName)) {
        throw "No official $Shape engine installed and patch-manifest.json has no official_base_url fallback."
    }
    $engRoot = Join-Path $ComponentsRoot "shapes\$Shape\engine"
    New-Item -ItemType Directory -Force -Path $engRoot | Out-Null

    $archiveName = Split-Path -Leaf $url
    $archivePath = Join-Path $TempRoot $archiveName
    $offlineArchive = if (-not [string]::IsNullOrWhiteSpace($OfflineDir)) { Join-Path $OfflineDir $archiveName } else { '' }
    if ($offlineArchive -and (Test-Path -LiteralPath $offlineArchive -PathType Leaf)) {
        Copy-Item -LiteralPath $offlineArchive -Destination $archivePath -Force
    } else {
        Write-Info "No official $Shape engine found locally; fetching signed Strata base runtime ($folderName)..."
        Invoke-DownloadFile $url $archivePath
    }

    $actualSha = Get-FileSha256Lower $archivePath
    if ($actualSha -ne $sha) {
        throw "Official base runtime SHA-256 mismatch for $archiveName (expected $sha, got $actualSha)."
    }
    Write-Ok "Verified $archiveName SHA-256."

    $stageDir = Join-Path $engRoot ('.base-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
    try {
        & tar.exe -xf $archivePath -C $stageDir
        if ($LASTEXITCODE -ne 0) {
            throw "tar.exe failed extracting $archiveName (exit $LASTEXITCODE)."
        }
        $pkgRoot = $stageDir
        if (-not (Test-Path -LiteralPath (Join-Path $pkgRoot 'engine-component.json') -PathType Leaf)) {
            $subs = @(Get-ChildItem -LiteralPath $stageDir -Directory)
            if ($subs.Count -eq 1 -and (Test-Path -LiteralPath (Join-Path $subs[0].FullName 'engine-component.json') -PathType Leaf)) {
                $pkgRoot = $subs[0].FullName
            } else {
                throw "Extracted $archiveName has no engine-component.json."
            }
        }
        $finalDir = Join-Path $engRoot $folderName
        if (Test-Path -LiteralPath $finalDir) {
            Remove-Item -LiteralPath $finalDir -Recurse -Force
        }
        if ($pkgRoot -ne $stageDir) {
            Move-Item -LiteralPath $pkgRoot -Destination $finalDir
            Remove-Item -LiteralPath $stageDir -Recurse -Force -ErrorAction SilentlyContinue
        } else {
            Move-Item -LiteralPath $stageDir -Destination $finalDir
        }
        Write-Ok "Installed official base runtime -> $finalDir"
    } finally {
        if (Test-Path -LiteralPath $stageDir) {
            Remove-Item -LiteralPath $stageDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Show-StrataPatchStatus([string]$ComponentsRoot) {
    Write-Host ''
    Write-Host "Strata Components Root: $ComponentsRoot" -ForegroundColor White
    foreach ($key in @('Inkling', 'Qwen4')) {
        $meta = $script:TargetMeta[$key]
        $shape = $meta.Shape
        $dirs = Get-ShapeEngineDirectories $ComponentsRoot $shape
        $pinned = Get-PinnedFolder $ComponentsRoot $shape
        Write-Host "`n[$($meta.DisplayName)] (shapes\$shape\engine)" -ForegroundColor Cyan
        if ($dirs.Count -eq 0) {
            Write-Host '  Not installed yet.' -ForegroundColor DarkGray
            continue
        }
        foreach ($d in $dirs) {
            $mPath = Join-Path $d.FullName 'engine-component.json'
            $tag = @()
            if ($d.Name.EndsWith('-local')) { $tag += 'rx9070-local' } else { $tag += 'official' }
            if ($pinned -eq $d.Name) { $tag += 'ACTIVE (pinned)' }
            $verStr = '?'
            $notes = ''
            if (Test-Path -LiteralPath $mPath -PathType Leaf) {
                try {
                    $m = Read-JsonFile $mPath
                    $verStr = [string]$m.version
                    if ($m.local -eq $true) { $notes = " [$($m.build_id)]" }
                } catch { }
            }
            $color = if ($pinned -eq $d.Name) { 'Green' } else { 'Gray' }
            Write-Host ("  - {0}  v{1}  ({2}){3}" -f $d.Name, $verStr, ($tag -join ', '), $notes) -ForegroundColor $color
        }
    }
    Write-Host ''
}

function Restore-StrataStock([string]$ComponentsRoot, [string[]]$Keys) {
    foreach ($key in $Keys) {
        $meta = $script:TargetMeta[$key]
        $shape = $meta.Shape
        $engRoot = Join-Path $ComponentsRoot "shapes\$shape\engine"
        $pinned = Get-PinnedFolder $ComponentsRoot $shape
        if ($pinned) {
            if ($PSCmdlet.ShouldProcess("shapes\$shape\.updates\state.json", "Clear engine.pinned ('$pinned')")) {
                Set-PinnedFolder $ComponentsRoot $shape $null
                Write-Ok "Unpinned '$pinned' for $($meta.DisplayName)."
            }
        }
        if (Test-Path -LiteralPath $engRoot -PathType Container) {
            $locals = @(Get-ChildItem -LiteralPath $engRoot -Directory | Where-Object { $_.Name.EndsWith('-local') })
            foreach ($loc in $locals) {
                if ($PSCmdlet.ShouldProcess($loc.FullName, 'Remove patched -local engine folder')) {
                    Remove-Item -LiteralPath $loc.FullName -Recurse -Force
                    Write-Ok "Removed $($loc.FullName)."
                }
            }
        }
    }
}

function Test-PatchedExecutable([string]$ExePath, [string]$WorkDir, [string]$ExpectedPrefix, [string[]]$ExtraPathDirs) {
    $sys32 = Join-Path $env:SystemRoot 'System32'
    $pathParts = @($WorkDir) + $ExtraPathDirs + @($sys32)
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ExePath
    $psi.Arguments = '--version'
    $psi.WorkingDirectory = $WorkDir
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $psi.EnvironmentVariables['PATH'] = ($pathParts -join ';')
    $psi.EnvironmentVariables['STRATA_NO_CRASH_DIALOG'] = '1'

    $proc = [System.Diagnostics.Process]::Start($psi)
    $stdout = $proc.StandardOutput.ReadToEnd()
    $stderr = $proc.StandardError.ReadToEnd()
    if (-not $proc.WaitForExit(15000)) {
        try { $proc.Kill() } catch { }
        throw "Smoke test timed out running $ExePath --version"
    }
    if ($proc.ExitCode -ne 0) {
        $hex = ('0x{0:X8}' -f ($proc.ExitCode -band 0xFFFFFFFF))
        throw "Smoke test failed for $(Split-Path -Leaf $ExePath) --version (exit $($proc.ExitCode) / $hex). STDERR: $stderr"
    }
    $firstLine = (($stdout -split "`r?`n") | Where-Object { $_.Trim() -ne '' } | Select-Object -First 1)
    if (-not $firstLine -or -not $firstLine.StartsWith($ExpectedPrefix)) {
        throw "Unexpected --version output from $(Split-Path -Leaf $ExePath): '$firstLine' (expected '$ExpectedPrefix ...')"
    }
    $ver = ''
    if ($firstLine -match '\b(\d+\.\d+\.\d+(?:\.\d+)?)\b') {
        $ver = $Matches[1]
    }
    return [pscustomobject]@{ Line = $firstLine.Trim(); Version = $ver }
}

function Apply-ShapePatch([string]$ComponentsRoot, $TargetMeta, $ManifestTarget, $ManifestRoot, [string]$TempRoot) {
    $shape = $TargetMeta.Shape
    $metaKey = $TargetMeta.Key
    $official = Get-LatestOfficialShapeFolder $ComponentsRoot $shape
    if (-not $official) {
        if ($PSCmdlet.ShouldProcess("shapes\$shape\engine", 'Download official signed Strata base runtime')) {
            Install-OfficialBasePackage $ComponentsRoot $shape $ManifestTarget $TempRoot
            $official = Get-LatestOfficialShapeFolder $ComponentsRoot $shape
        } else {
            Write-Info "WhatIf: would install official base runtime for $shape"
            return
        }
    }
    if (-not $official) {
        throw "Could not find or install an official $shape package."
    }

    if ($ManifestTarget.min_base_version -and (Compare-VersionStrings $official.Version ([string]$ManifestTarget.min_base_version)) -lt 0) {
        throw "$shape official base version $($official.Version) is older than minimum $($ManifestTarget.min_base_version). Run 'strata update' first."
    }
    if ($ManifestTarget.max_tested_base_version -and (Compare-VersionStrings $official.Version ([string]$ManifestTarget.max_tested_base_version)) -gt 0) {
        Write-WarnLine "Installed official $shape version ($($official.Version)) is newer than tested ($($ManifestTarget.max_tested_base_version)). Smoke test will verify DLL compatibility."
    }

    if ($ManifestTarget.required_dlls) {
        foreach ($dll in $ManifestTarget.required_dlls) {
            if (-not (Test-Path -LiteralPath (Join-Path $official.Dir.FullName ([string]$dll)) -PathType Leaf)) {
                throw "Required runtime DLL '$dll' is missing from $($official.Dir.FullName). Official Strata may have bumped ROCm ABI."
            }
        }
    }

    # Fetch and verify patched zip
    $assetName = [string]$ManifestTarget.asset
    $assetSha  = ([string]$ManifestTarget.sha256).ToLowerInvariant()
    $zipPath   = Join-Path $TempRoot $assetName
    if (-not [string]::IsNullOrWhiteSpace($OfflineDir)) {
        $srcZip = Join-Path $OfflineDir $assetName
        if (-not (Test-Path -LiteralPath $srcZip -PathType Leaf)) {
            throw "Offline zip not found: $srcZip"
        }
        Copy-Item -LiteralPath $srcZip -Destination $zipPath -Force
    } else {
        $assetUrl = if ($ManifestTarget.url) { [string]$ManifestTarget.url } else { "$(Get-ManifestBaseUrl)/$assetName" }
        Invoke-DownloadFile $assetUrl $zipPath
    }
    $actualZipSha = Get-FileSha256Lower $zipPath
    if ($actualZipSha -ne $assetSha) {
        throw "Patched archive SHA-256 mismatch for $assetName (expected $assetSha, got $actualZipSha)."
    }
    Write-Ok "Verified $assetName SHA-256."

    $unzipDir = Join-Path $TempRoot ("unzip-$shape")
    New-Item -ItemType Directory -Force -Path $unzipDir | Out-Null
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $unzipDir)

    $patchedExeSrc = Join-Path $unzipDir $TargetMeta.ReplaceExe
    if (-not (Test-Path -LiteralPath $patchedExeSrc -PathType Leaf)) {
        throw "Archive $assetName did not contain $($TargetMeta.ReplaceExe)."
    }

    $engRoot = Join-Path $ComponentsRoot "shapes\$shape\engine"
    $stageDir = Join-Path $engRoot ('.patch-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
    if (-not $PSCmdlet.ShouldProcess($engRoot, "Create RX 9070 XT patched package for $($TargetMeta.DisplayName)")) {
        return
    }

    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
    try {
        # Copy all files from untouched official base runtime except manifest
        foreach ($item in (Get-ChildItem -LiteralPath $official.Dir.FullName -Force)) {
            if ($item.Name -eq 'engine-component.json') { continue }
            Copy-Item -LiteralPath $item.FullName -Destination (Join-Path $stageDir $item.Name) -Recurse -Force
        }

        # Overwrite target executable with verified patched executable
        Copy-Item -LiteralPath $patchedExeSrc -Destination (Join-Path $stageDir $TargetMeta.ReplaceExe) -Force

        # Optional hipBLASLt runtime copy for Inkling 2 Mini from local main Strata engine
        $extraLibDirs = @()
        $hasRocmBinInOfficial = Test-Path -LiteralPath (Join-Path $stageDir 'rocm\bin') -PathType Container
        if ($hasRocmBinInOfficial) { $extraLibDirs += (Join-Path $stageDir 'rocm\bin') }
        if ($shape -eq 'inkling2' -and -not $NoHipBlasLt -and -not $hasRocmBinInOfficial) {
            $mainEng = Get-LatestOfficialMainEngineDir $ComponentsRoot
            $srcRocmBin = if ($mainEng) { Join-Path $mainEng 'rocm\bin' } else { '' }
            if ($srcRocmBin -and (Test-Path -LiteralPath (Join-Path $srcRocmBin 'libhipblaslt.dll') -PathType Leaf)) {
                $dstRocmBin = Join-Path $stageDir 'rocm\bin'
                New-Item -ItemType Directory -Force -Path $dstRocmBin | Out-Null
                foreach ($dllName in @('libhipblaslt.dll', 'libtensilelite-host.dll', 'origami.dll')) {
                    $p = Join-Path $srcRocmBin $dllName
                    if (Test-Path -LiteralPath $p -PathType Leaf) {
                        Copy-Item -LiteralPath $p -Destination (Join-Path $dstRocmBin $dllName) -Force
                    }
                }
                $srcLib1201 = Join-Path $srcRocmBin 'hipblaslt\library\gfx1201'
                if (Test-Path -LiteralPath $srcLib1201 -PathType Container) {
                    $dstLib1201 = Join-Path $dstRocmBin 'hipblaslt\library\gfx1201'
                    New-Item -ItemType Directory -Force -Path $dstLib1201 | Out-Null
                    Copy-Item -LiteralPath (Join-Path $srcLib1201 '*') -Destination $dstLib1201 -Recurse -Force
                }
                $extraLibDirs += $dstRocmBin
                Write-Info 'Bundled local gfx1201 hipBLASLt runtime into Inkling -local package.'
            }
        }

        # Update BUILD.json if present
        $buildJsonPath = Join-Path $stageDir 'BUILD.json'
        $buildObj = @{}
        if (Test-Path -LiteralPath $buildJsonPath -PathType Leaf) {
            $rawB = Read-JsonFile $buildJsonPath
            foreach ($prop in $rawB.PSObject.Properties) { $buildObj[$prop.Name] = $prop.Value }
        }
        $buildObj['rx9070xt_patch'] = [string]$ManifestRoot.release_tag
        if ($extraLibDirs.Count -gt 0) {
            $buildObj['lib_dirs'] = [string[]]@('rocm/bin')
        }

        # Smoke test before finalizing manifest & pin
        $smokeEntry = Join-Path $stageDir ([string]$official.Manifest.entrypoint)
        $entryPrefix = ([string]$official.Manifest.entrypoint) -replace '\.exe$', ''
        $smokeRes = Test-PatchedExecutable $smokeEntry $stageDir $entryPrefix $extraLibDirs
        Write-Ok "Entrypoint smoke test passed: $($smokeRes.Line)"
        if ($TargetMeta.ReplaceExe -ne [string]$official.Manifest.entrypoint) {
            $repExe = Join-Path $stageDir $TargetMeta.ReplaceExe
            $repPrefix = $TargetMeta.ReplaceExe -replace '\.exe$', ''
            $repRes = Test-PatchedExecutable $repExe $stageDir $repPrefix $extraLibDirs
            Write-Ok "Target binary smoke test passed: $($repRes.Line)"
            $patchedVer = if ($repRes.Version) { $repRes.Version } else { [string]$ManifestTarget.patched_version }
        } else {
            $patchedVer = if ($smokeRes.Version) { $smokeRes.Version } else { [string]$ManifestTarget.patched_version }
        }

        $pkgVersion = Max-VersionString $official.Version $patchedVer
        $buildObj['version'] = $pkgVersion
        $buildObj['archs'] = 'gfx1201'
        Write-Utf8NoBom $buildJsonPath (($buildObj | ConvertTo-Json -Depth 6) + "`n")

        # Build complete SHA-256 manifest for every regular file in staging
        $fileEntries = @()
        $stageFull = (Resolve-PathOrFull $stageDir).TrimEnd('\') + '\'
        $allFiles = @(Get-ChildItem -LiteralPath $stageDir -File -Recurse | Sort-Object FullName)
        foreach ($f in $allFiles) {
            if ($f.Name -eq 'engine-component.json') { continue }
            $rel = $f.FullName.Substring($stageFull.Length).Replace('\', '/')
            $fileEntries += [ordered]@{
                path   = $rel
                sha256 = (Get-FileSha256Lower $f.FullName)
                bytes  = [int64]$f.Length
            }
        }

        $manifestOut = [ordered]@{
            schema_version = 2
            id             = $TargetMeta.ComponentId
            name           = $TargetMeta.ComponentId
            version        = $pkgVersion
            platform       = 'windows-x86_64'
            backend        = 'hip'
            archs          = [string[]]@('gfx1201')
            min_driver     = @{}
            build_id       = "local:strata-9070xt-$($ManifestRoot.release_tag)"
            min_runtime    = $null
            entrypoint     = [string]$official.Manifest.entrypoint
            files          = $fileEntries
            signature      = $null
            local          = $true
            shape          = $shape
            variant        = 'rx9070'
            notes          = "RX 9070 / RX 9070 XT (gfx1201) optimized build ($($ManifestRoot.release_tag)); base runtime $($official.Version)"
        }
        Write-Utf8NoBom (Join-Path $stageDir 'engine-component.json') (($manifestOut | ConvertTo-Json -Depth 8) + "`n")

        # Remove any older -local folders for this shape before promoting new one
        $finalFolderName = "$pkgVersion-windows-x86_64-hip-rx9070-local"
        $finalDir = Join-Path $engRoot $finalFolderName
        foreach ($oldLoc in @(Get-ChildItem -LiteralPath $engRoot -Directory | Where-Object { $_.Name.EndsWith('-local') })) {
            Remove-Item -LiteralPath $oldLoc.FullName -Recurse -Force
        }
        Move-Item -LiteralPath $stageDir -Destination $finalDir
        Set-PinnedFolder $ComponentsRoot $shape $finalFolderName
        Write-Ok "Activated $finalFolderName (pinned in shapes\$shape\.updates\state.json)."
    } finally {
        if (Test-Path -LiteralPath $stageDir) {
            Remove-Item -LiteralPath $stageDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Select-InteractiveAction {
    Write-Host ''
    Write-Host '============================================================' -ForegroundColor DarkCyan
    Write-Host '  Strata RX 9070 / RX 9070 XT (gfx1201) Auto-Patcher' -ForegroundColor White
    Write-Host '============================================================' -ForegroundColor DarkCyan
    Write-Host '  [1] Inkling 2 Mini     (strata-inkling.exe)' -ForegroundColor Green
    Write-Host '  [2] Qwen4-35B-A3B      (strata-q4-lite.exe)' -ForegroundColor Green
    Write-Host '  [3] Both               (Inkling 2 Mini + Qwen4-35B-A3B)' -ForegroundColor Cyan
    Write-Host '  [4] Show current patch status'
    Write-Host '  [5] Restore stock official engines (uninstall patches)' -ForegroundColor Yellow
    Write-Host '  [Q] Quit'
    Write-Host ''
    $choice = (Read-Host 'Select an option [1-5/Q]').Trim().ToUpperInvariant()
    switch ($choice) {
        '1' { return 'Inkling' }
        '2' { return 'Qwen4' }
        '3' { return 'Both' }
        '4' { return 'Status' }
        '5' { return 'Uninstall' }
        'Q' { return 'Quit' }
        default { throw "Invalid selection: '$choice'" }
    }
}

# ---- Entrypoint ----
$componentsRoot = Get-StrataComponentsRoot

if ($Status) {
    Show-StrataPatchStatus $componentsRoot
    return
}
if ($Uninstall) {
    Test-EnvironmentPreflight
    Restore-StrataStock $componentsRoot @('Inkling', 'Qwen4')
    Show-StrataPatchStatus $componentsRoot
    return
}

$action = $Model
if ([string]::IsNullOrWhiteSpace($action)) {
    Show-StrataPatchStatus $componentsRoot
    $action = Select-InteractiveAction
}

switch ($action) {
    'Quit'      { return }
    'Status'    { Show-StrataPatchStatus $componentsRoot; return }
    'Uninstall' {
        Test-EnvironmentPreflight
        Restore-StrataStock $componentsRoot @('Inkling', 'Qwen4')
        Show-StrataPatchStatus $componentsRoot
        return
    }
}

$selectedKeys = switch ($action) {
    'Inkling' { @('Inkling') }
    'Qwen4'   { @('Qwen4') }
    'Both'    { @('Inkling', 'Qwen4') }
    default   { throw "Unknown target: $action" }
}

Test-EnvironmentPreflight

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('strata-9070xt-patch-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
try {
    $manifestPath = Join-Path $tempRoot 'patch-manifest.json'
    if (-not [string]::IsNullOrWhiteSpace($OfflineDir)) {
        $srcManifest = Join-Path $OfflineDir 'patch-manifest.json'
        if (-not (Test-Path -LiteralPath $srcManifest -PathType Leaf)) {
            throw "Offline manifest not found: $srcManifest"
        }
        Copy-Item -LiteralPath $srcManifest -Destination $manifestPath -Force
    } else {
        $manifestUrl = "$(Get-ManifestBaseUrl)/patch-manifest.json"
        Invoke-DownloadFile $manifestUrl $manifestPath
    }
    $manifest = Read-JsonFile $manifestPath

    foreach ($k in $selectedKeys) {
        $meta = $script:TargetMeta[$k]
        $targetProp = $meta.Shape
        $mTarget = $manifest.targets.$targetProp
        if (-not $mTarget) {
            throw "patch-manifest.json does not include target '$targetProp'."
        }
        Write-Host "`n--- Patching $($meta.DisplayName) ---" -ForegroundColor White
        Apply-ShapePatch $componentsRoot $meta $mTarget $manifest $tempRoot
    }

    Show-StrataPatchStatus $componentsRoot
    Write-Ok 'Done. Launch or restart Strata Desktop to run on your RX 9070 XT optimized engine(s).'
} finally {
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
