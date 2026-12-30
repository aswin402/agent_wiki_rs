<#
.SYNOPSIS
    Single-command Windows installer for the agent-wiki MCP server binary.

.DESCRIPTION
    Downloads and verifies the prebuilt Windows agent-wiki release binary from GitHub
    (with automatic forge/cargo source-build fallback), installs it to
    %LOCALAPPDATA%\agent-wiki\bin, adds it to User PATH, verifies the MCP stdio server,
    and optionally registers it into Claude Code, Claude Desktop, Cursor, Codex,
    OpenCode, or Windsurf.

.EXAMPLE
    irm https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.ps1 | iex

.EXAMPLE
    $env:AGENT_WIKI_MCP_CLIENT = "auto"
    irm https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.ps1 | iex

.EXAMPLE
    .\install.ps1 -Client claude-desktop,cursor -Profile core
#>
[CmdletBinding()]
param(
    [string]$Version = $(if ($env:AGENT_WIKI_VERSION) { $env:AGENT_WIKI_VERSION } else { "latest" }),
    [string]$InstallDir = $(if ($env:AGENT_WIKI_INSTALL_DIR) { $env:AGENT_WIKI_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "agent-wiki\bin" }),
    [ValidateSet("core", "dev", "full")]
    [string]$Profile = $(if ($env:AGENT_WIKI_MCP_PROFILE) { $env:AGENT_WIKI_MCP_PROFILE } else { "core" }),
    [string]$Client = $(if ($env:AGENT_WIKI_MCP_CLIENT) { $env:AGENT_WIKI_MCP_CLIENT } else { "none" }),
    [string]$DbPath = $(if ($env:AGENT_WIKI_DB) { $env:AGENT_WIKI_DB } else { "" }),
    [string]$LocalBin = $(if ($env:AGENT_WIKI_LOCAL_BIN) { $env:AGENT_WIKI_LOCAL_BIN } else { "" }),
    [switch]$FromSource,
    [switch]$NoVerify,
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

$RepoOwner = "aswin402"
$RepoName = "agent_wiki_rs"
$RepoUrl = "https://github.com/$RepoOwner/$RepoName"
$BinName = "agent-wiki.exe"

if ($env:AGENT_WIKI_FROM_SOURCE -eq "1") {
    $FromSource = $true
}

function Write-Log([string]$Message) {
    Write-Host "[agent-wiki] $Message"
}

function Write-Warn([string]$Message) {
    Write-Warning "[agent-wiki] $Message"
}

function Resolve-Version([string]$Requested) {
    if ($Requested -ne "latest") {
        if ($Requested -notlike "v*") { return "v$Requested" }
        return $Requested
    }

    try {
        $req = [System.Net.HttpWebRequest]::Create("$RepoUrl/releases/latest")
        $req.AllowAutoRedirect = $true
        $req.UserAgent = "agent-wiki-installer"
        $resp = $req.GetResponse()
        $finalUri = $resp.ResponseUri.AbsoluteUri
        $resp.Close()
        if ($finalUri -match "/releases/tag/([^/?#]+)$") {
            return $Matches[1]
        }
    } catch {
        # Fallback to GitHub Releases API below
    }

    try {
        $api = Invoke-RestMethod -Uri "https://api.github.com/repos/$RepoOwner/$RepoName/releases/latest" -Headers @{ "User-Agent" = "agent-wiki-installer" }
        if ($api.tag_name) {
            return [string]$api.tag_name
        }
    } catch {
        if ($FromSource) { return "main" }
        throw "Could not resolve latest release tag from GitHub. Pass -Version vX.Y.Z or -FromSource."
    }

    throw "Could not resolve latest release tag from GitHub."
}

function Get-RustBuilder {
    foreach ($name in @("forge", "cargo")) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
        $cargoBin = Join-Path $env:USERPROFILE ".cargo\bin\$name.exe"
        if (Test-Path $cargoBin) { return $cargoBin }
    }
    return $null
}

function Try-DownloadPrebuilt([string]$Tag, [string]$Target, [string]$WorkDir) {
    $archiveName = "agent-wiki-$Tag-$Target.zip"
    $archiveUrl = "$RepoUrl/releases/download/$Tag/$archiveName"
    $shaUrl = "$archiveUrl.sha256"
    $archivePath = Join-Path $WorkDir $archiveName
    $shaPath = Join-Path $WorkDir "$archiveName.sha256"

    Write-Log "Downloading prebuilt binary ($Tag, $Target)..."
    try {
        Invoke-WebRequest -Uri $archiveUrl -OutFile $archivePath -UseBasicParsing
    } catch {
        Write-Warn "No prebuilt archive found at $archiveUrl."
        return $null
    }

    try {
        Invoke-WebRequest -Uri $shaUrl -OutFile $shaPath -UseBasicParsing
        $expected = ((Get-Content $shaPath -Raw).Trim() -split "\s+")[0].ToLowerInvariant()
        $actual = (Get-FileHash -Path $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($expected -and ($actual -ne $expected)) {
            throw "SHA-256 verification failed for $archiveName! Expected $expected, got $actual."
        }
        Write-Log "Verified SHA-256 checksum ($actual)."
    } catch {
        if ($_.Exception.Message -like "SHA-256 verification failed*") {
            throw
        }
        Write-Warn "Checksum file $archiveName.sha256 not found; continuing without checksum verification."
    }

    $extractDir = Join-Path $WorkDir "extract"
    Expand-Archive -Path $archivePath -DestinationPath $extractDir -Force
    $found = Get-ChildItem -Path $extractDir -Filter $BinName -Recurse | Select-Object -First 1
    if (-not $found) {
        throw "Downloaded archive did not contain $BinName."
    }
    return $found.FullName
}

function Build-FromSource([string]$Tag, [string]$WorkDir) {
    $builder = Get-RustBuilder
    if (-not $builder) {
        throw "No prebuilt binary available and neither 'forge' nor 'cargo' was found. Install Rust via https://rustup.rs and re-run."
    }
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "'git' is required for source builds. Install git and retry."
    }

    $srcDir = Join-Path $WorkDir "src"
    Write-Log "Building agent-wiki from source ($Tag) using $builder (zero external crates)..."
    if ($Tag -eq "main" -or $Tag -eq "latest") {
        & git clone --depth 1 "$RepoUrl.git" $srcDir
    } else {
        & git clone --depth 1 --branch $Tag "$RepoUrl.git" $srcDir
        if ($LASTEXITCODE -ne 0) {
            Write-Warn "Tag '$Tag' not found; cloning default branch."
            & git clone --depth 1 "$RepoUrl.git" $srcDir
        }
    }
    if ($LASTEXITCODE -ne 0) { throw "git clone failed." }

    Push-Location $srcDir
    try {
        & $builder build --release --bin agent-wiki
        if ($LASTEXITCODE -ne 0) { throw "Source build failed." }
    } finally {
        Pop-Location
    }

    $built = Join-Path $srcDir "target\release\$BinName"
    if (-not (Test-Path $built)) {
        throw "Source build finished but $built was not found."
    }
    return $built
}

function Add-ToUserPath([string]$Dir) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $segments = @()
    if ($userPath) {
        $segments = $userPath -split ";" | Where-Object { $_ -ne "" }
    }
    $normalized = $Dir.TrimEnd("\")
    $alreadyPresent = $false
    foreach ($seg in $segments) {
        if ($seg.TrimEnd("\").Equals($normalized, [System.StringComparison]::OrdinalIgnoreCase)) {
            $alreadyPresent = $true
            break
        }
    }
    if (-not $alreadyPresent) {
        $newPath = ($segments + $Dir) -join ";"
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        Write-Log "Added $Dir to User PATH (restart terminals to pick it up)."
    }
    if (-not (($env:PATH -split ";") -contains $Dir)) {
        $env:PATH = "$Dir;$env:PATH"
    }
}

function Verify-McpBinary([string]$InstalledBin, [string]$WorkDir) {
    if ($NoVerify) { return }

    & $InstalledBin --help | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Installed binary failed '--help' verification."
    }

    $smokeDb = Join-Path $WorkDir "mcp_smoke.json"
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $InstalledBin
    $psi.Arguments = "mcp --profile $Profile"
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.EnvironmentVariables["AGENT_WIKI_DB"] = $smokeDb

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()
    $proc.StandardInput.WriteLine('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"agent-wiki-installer","version":"1.0"}}}')
    $proc.StandardInput.WriteLine('{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}')
    $proc.StandardInput.Close()
    $stdout = $proc.StandardOutput.ReadToEnd()
    $proc.WaitForExit(15000) | Out-Null

    if (($stdout -notmatch '"protocolVersion"') -or ($stdout -notmatch '"wiki_ask"')) {
        throw "Installed binary failed MCP JSON-RPC initialize/tools/list verification."
    }
    Write-Log "Verified MCP stdio server (profile=$Profile, JSON-RPC initialize + tools/list OK)."
}

function ConvertTo-Hashtable($Obj) {
    if ($null -eq $Obj) { return @{} }
    if ($Obj -is [System.Collections.IDictionary]) {
        $ht = [ordered]@{}
        foreach ($k in $Obj.Keys) { $ht[$k] = ConvertTo-Hashtable $Obj[$k] }
        return $ht
    }
    if ($Obj -is [System.Management.Automation.PSCustomObject]) {
        $ht = [ordered]@{}
        foreach ($p in $Obj.PSObject.Properties) { $ht[$p.Name] = ConvertTo-Hashtable $p.Value }
        return $ht
    }
    if ($Obj -is [System.Collections.IEnumerable] -and -not ($Obj -is [string])) {
        $list = @()
        foreach ($item in $Obj) { $list += ,(ConvertTo-Hashtable $item) }
        return $list
    }
    return $Obj
}

function Upsert-JsonMcpConfig([string]$ConfigPath, [string]$SchemaKind, [string]$InstalledBin, [string]$DefaultDb) {
    $dir = Split-Path -Parent $ConfigPath
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }

    $data = [ordered]@{}
    if (Test-Path $ConfigPath) {
        Copy-Item $ConfigPath "$ConfigPath.bak" -Force
        $raw = (Get-Content $ConfigPath -Raw).Trim()
        if ($raw) {
            $data = ConvertTo-Hashtable ($raw | ConvertFrom-Json)
        }
    }

    if ($SchemaKind -eq "opencode") {
        if (-not $data.Contains("mcp") -or $null -eq $data["mcp"]) {
            $data["mcp"] = [ordered]@{}
        }
        $entry = [ordered]@{
            type = "local"
            command = @($InstalledBin, "mcp", "--profile", $Profile)
            enabled = $true
        }
        if ($DefaultDb) {
            $entry["environment"] = [ordered]@{ AGENT_WIKI_DB = $DefaultDb }
        }
        $data["mcp"]["agent-wiki"] = $entry
    } else {
        if (-not $data.Contains("mcpServers") -or $null -eq $data["mcpServers"]) {
            $data["mcpServers"] = [ordered]@{}
        }
        $entry = [ordered]@{
            command = $InstalledBin
            args = @("mcp", "--profile", $Profile)
        }
        if ($DefaultDb) {
            $entry["env"] = [ordered]@{ AGENT_WIKI_DB = $DefaultDb }
        }
        $data["mcpServers"]["agent-wiki"] = $entry
    }

    $json = $data | ConvertTo-Json -Depth 16
    $tmp = "$ConfigPath.tmp"
    [System.IO.File]::WriteAllText($tmp, $json + "`n", (New-Object System.Text.UTF8Encoding($false)))
    Move-Item -Force $tmp $ConfigPath
}

function Upsert-CodexToml([string]$ConfigPath, [string]$InstalledBin, [string]$DefaultDb) {
    $dir = Split-Path -Parent $ConfigPath
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
    $kept = New-Object System.Collections.Generic.List[string]
    if (Test-Path $ConfigPath) {
        Copy-Item $ConfigPath "$ConfigPath.bak" -Force
        $skip = $false
        foreach ($line in (Get-Content $ConfigPath)) {
            if ($line -match '^\[mcp_servers\.("agent-wiki"|agent-wiki)(\.env)?\]\s*$') {
                $skip = $true
                continue
            }
            if ($line -match '^\[') {
                $skip = $false
            }
            if (-not $skip) {
                $kept.Add($line)
            }
        }
    }

    $escapedBin = $InstalledBin.Replace("\", "\\")
    if ($kept.Count -gt 0) { $kept.Add("") }
    $kept.Add('[mcp_servers."agent-wiki"]')
    $kept.Add("command = `"$escapedBin`"")
    $kept.Add("args = [`"mcp`", `"--profile`", `"$Profile`"]")
    if ($DefaultDb) {
        $escapedDb = $DefaultDb.Replace("\", "\\")
        $kept.Add("")
        $kept.Add('[mcp_servers."agent-wiki".env]')
        $kept.Add("AGENT_WIKI_DB = `"$escapedDb`"")
    }

    [System.IO.File]::WriteAllText($ConfigPath, ($kept -join "`n") + "`n", (New-Object System.Text.UTF8Encoding($false)))
}

function Configure-SingleClient([string]$Name, [string]$InstalledBin) {
    switch ($Name.ToLowerInvariant()) {
        { $_ -in @("claude", "claude-code") } {
            $claudeCmd = Get-Command claude -ErrorAction SilentlyContinue
            if ($claudeCmd -and -not $env:AGENT_WIKI_NO_CLIENT_CLI) {
                & claude mcp remove -s user agent-wiki 2>$null | Out-Null
                if ($DbPath) {
                    & claude mcp add -s user -e "AGENT_WIKI_DB=$DbPath" agent-wiki -- $InstalledBin mcp --profile $Profile
                } else {
                    & claude mcp add -s user agent-wiki -- $InstalledBin mcp --profile $Profile
                }
                Write-Log "Registered MCP server in Claude Code via 'claude mcp add'."
            } else {
                $cfg = Join-Path $env:USERPROFILE ".claude.json"
                Upsert-JsonMcpConfig $cfg "mcpServers" $InstalledBin $DbPath
                Write-Log "Registered MCP server in Claude Code config -> $cfg"
            }
        }
        "claude-desktop" {
            $cfg = Join-Path $env:APPDATA "Claude\claude_desktop_config.json"
            $guiDb = if ($DbPath) { $DbPath } else { Join-Path $env:USERPROFILE ".agent_wiki\store.json" }
            Upsert-JsonMcpConfig $cfg "mcpServers" $InstalledBin $guiDb
            Write-Log "Registered MCP server in Claude Desktop -> $cfg"
        }
        "cursor" {
            $cfg = Join-Path $env:USERPROFILE ".cursor\mcp.json"
            Upsert-JsonMcpConfig $cfg "mcpServers" $InstalledBin $DbPath
            Write-Log "Registered MCP server in Cursor -> $cfg"
        }
        "windsurf" {
            $cfg = Join-Path $env:USERPROFILE ".codeium\windsurf\mcp_config.json"
            Upsert-JsonMcpConfig $cfg "mcpServers" $InstalledBin $DbPath
            Write-Log "Registered MCP server in Windsurf -> $cfg"
        }
        "opencode" {
            $cfg = Join-Path $env:USERPROFILE ".config\opencode\opencode.json"
            Upsert-JsonMcpConfig $cfg "opencode" $InstalledBin $DbPath
            Write-Log "Registered MCP server in OpenCode -> $cfg"
        }
        "codex" {
            $codexCmd = Get-Command codex -ErrorAction SilentlyContinue
            if ($codexCmd -and -not $env:AGENT_WIKI_NO_CLIENT_CLI) {
                & codex mcp remove agent-wiki 2>$null | Out-Null
                if ($DbPath) {
                    & codex mcp add agent-wiki --env "AGENT_WIKI_DB=$DbPath" -- $InstalledBin mcp --profile $Profile
                } else {
                    & codex mcp add agent-wiki -- $InstalledBin mcp --profile $Profile
                }
                Write-Log "Registered MCP server in Codex CLI via 'codex mcp add'."
            } else {
                $cfg = Join-Path $env:USERPROFILE ".codex\config.toml"
                Upsert-CodexToml $cfg $InstalledBin $DbPath
                Write-Log "Registered MCP server in Codex config -> $cfg"
            }
        }
        default {
            Write-Warn "Unknown MCP client '$Name'. Supported: claude, claude-desktop, cursor, codex, opencode, windsurf, auto, all, none."
        }
    }
}

function Configure-Clients([string]$InstalledBin) {
    if (-not $Client -or $Client -eq "none") { return }

    if ($Client -eq "all") {
        foreach ($c in @("claude", "claude-desktop", "cursor", "codex", "opencode", "windsurf")) {
            Configure-SingleClient $c $InstalledBin
        }
        return
    }

    if ($Client -eq "auto") {
        $matched = $false
        if ((Get-Command claude -ErrorAction SilentlyContinue) -or (Test-Path (Join-Path $env:USERPROFILE ".claude.json"))) {
            Configure-SingleClient "claude" $InstalledBin; $matched = $true
        }
        if (Test-Path (Join-Path $env:APPDATA "Claude")) {
            Configure-SingleClient "claude-desktop" $InstalledBin; $matched = $true
        }
        if (Test-Path (Join-Path $env:USERPROFILE ".cursor")) {
            Configure-SingleClient "cursor" $InstalledBin; $matched = $true
        }
        if ((Get-Command codex -ErrorAction SilentlyContinue) -or (Test-Path (Join-Path $env:USERPROFILE ".codex"))) {
            Configure-SingleClient "codex" $InstalledBin; $matched = $true
        }
        if ((Get-Command opencode -ErrorAction SilentlyContinue) -or (Test-Path (Join-Path $env:USERPROFILE ".config\opencode"))) {
            Configure-SingleClient "opencode" $InstalledBin; $matched = $true
        }
        if (Test-Path (Join-Path $env:USERPROFILE ".codeium\windsurf")) {
            Configure-SingleClient "windsurf" $InstalledBin; $matched = $true
        }
        if (-not $matched) {
            Write-Log "No existing AI MCP clients detected for '-Client auto'."
        }
        return
    }

    foreach ($part in ($Client -split ",")) {
        $trimmed = $part.Trim()
        if ($trimmed) {
            Configure-SingleClient $trimmed $InstalledBin
        }
    }
}

if ($Uninstall) {
    $targetBin = Join-Path $InstallDir $BinName
    if (Test-Path $targetBin) {
        Remove-Item -Force $targetBin
        Write-Log "Removed $targetBin"
    } else {
        Write-Warn "No binary found at $targetBin"
    }
    exit 0
}

$workDir = Join-Path ([System.IO.Path]::GetTempPath()) ("agent-wiki-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $workDir | Out-Null

try {
    $stagedBin = $null
    if ($LocalBin) {
        if (-not (Test-Path $LocalBin)) { throw "Local binary not found: $LocalBin" }
        Write-Log "Installing from local binary: $LocalBin"
        $stagedBin = $LocalBin
    } else {
        $arch = $env:PROCESSOR_ARCHITECTURE
        $target = switch ($arch) {
            "AMD64" { "x86_64-pc-windows-msvc" }
            "ARM64" { "aarch64-pc-windows-msvc" }
            default { "x86_64-pc-windows-msvc" }
        }
        $tag = Resolve-Version $Version
        if ($FromSource) {
            $stagedBin = Build-FromSource $tag $workDir
        } else {
            $stagedBin = Try-DownloadPrebuilt $tag $target $workDir
            if (-not $stagedBin) {
                Write-Log "Falling back to building from source..."
                $stagedBin = Build-FromSource $tag $workDir
            }
        }
    }

    if (-not (Test-Path $InstallDir)) {
        New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    }
    $installedBin = Join-Path $InstallDir $BinName
    Copy-Item -Force $stagedBin $installedBin
    Write-Log "Installed agent-wiki -> $installedBin"

    Add-ToUserPath $InstallDir
    Verify-McpBinary $installedBin $workDir
    Configure-Clients $installedBin

    Write-Host ""
    Write-Host "agent-wiki MCP server is installed at:"
    Write-Host "  $installedBin"
    Write-Host ""
    if (-not $Client -or $Client -eq "none") {
        $escapedJsonBin = $installedBin.Replace("\", "\\")
        Write-Host "MCP server config (copy into Claude Desktop / Cursor / Windsurf / Claude Code):"
        Write-Host "{"
        Write-Host '  "mcpServers": {'
        Write-Host '    "agent-wiki": {'
        Write-Host "      `"command`": `"$escapedJsonBin`","
        Write-Host "      `"args`": [`"mcp`", `"--profile`", `"$Profile`"]"
        Write-Host "    }"
        Write-Host "  }"
        Write-Host "}"
        Write-Host ""
        Write-Host "Or auto-register into your AI clients:"
        Write-Host '  $env:AGENT_WIKI_MCP_CLIENT="auto"; irm https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.ps1 | iex'
    }
    Write-Host ""
    Write-Host "Quick start:"
    Write-Host "  agent-wiki --help"
    Write-Host "  agent-wiki mcp --profile $Profile"
    Write-Host "  agent-wiki mcp-http --profile $Profile"
} finally {
    if (Test-Path $workDir) {
        Remove-Item -Recurse -Force $workDir -ErrorAction SilentlyContinue
    }
}
