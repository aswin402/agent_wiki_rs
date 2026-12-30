#!/usr/bin/env sh
# Single-command installer for the agent-wiki MCP server binary.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh | sh -s -- --client auto
#   curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh | sh -s -- --client claude,cursor --profile core
#
# Environment variables:
#   AGENT_WIKI_VERSION      Release tag to install (default: latest)
#   AGENT_WIKI_INSTALL_DIR  Destination directory for agent-wiki (default: $HOME/.local/bin)
#   AGENT_WIKI_MCP_PROFILE  MCP tool profile: core | dev | full (default: core)
#   AGENT_WIKI_MCP_CLIENT   Comma-separated clients to configure:
#                           none | auto | all | claude | claude-desktop | cursor | codex | opencode | windsurf
#   AGENT_WIKI_DB           Optional store path for generated MCP configs
#   AGENT_WIKI_LOCAL_BIN    Install from an existing local binary instead of downloading
#   AGENT_WIKI_FROM_SOURCE  Set to 1 to force building from source via forge/cargo

set -eu

REPO_OWNER="aswin402"
REPO_NAME="agent_wiki_rs"
REPO_URL="https://github.com/${REPO_OWNER}/${REPO_NAME}"
RAW_URL="https://raw.githubusercontent.com/${REPO_OWNER}/${REPO_NAME}/main"
BIN_NAME="agent-wiki"

VERSION="${AGENT_WIKI_VERSION:-latest}"
INSTALL_DIR="${AGENT_WIKI_INSTALL_DIR:-}"
MCP_PROFILE="${AGENT_WIKI_MCP_PROFILE:-core}"
MCP_CLIENTS="${AGENT_WIKI_MCP_CLIENT:-none}"
DB_PATH="${AGENT_WIKI_DB:-}"
LOCAL_BIN="${AGENT_WIKI_LOCAL_BIN:-}"
FROM_SOURCE="${AGENT_WIKI_FROM_SOURCE:-0}"
SYSTEM_INSTALL=0
NO_VERIFY=0
UNINSTALL=0

TMP_DIR=""

cleanup() {
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
}
trap cleanup EXIT INT TERM

log() {
    printf '[agent-wiki] %s\n' "$*"
}

warn() {
    printf '[agent-wiki] WARN: %s\n' "$*" >&2
}

die() {
    printf '[agent-wiki] ERROR: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
agent-wiki MCP installer (Linux & macOS)

USAGE:
  install.sh [OPTIONS]

OPTIONS:
  -v, --version <tag>       Release tag to install (default: latest, e.g. v0.26.0)
  -d, --dir <path>          Install directory (default: ~/.local/bin)
      --system              Install to /usr/local/bin
  -p, --profile <profile>   MCP tool profile: core | dev | full (default: core)
  -c, --client <clients>    Register MCP server in client config(s):
                            none | auto | all | claude | claude-desktop |
                            cursor | codex | opencode | windsurf
                            (comma-separated, e.g. --client claude,cursor)
      --db <path>           Explicit AGENT_WIKI_DB path for registered MCP configs
      --from-source         Build from source with forge or cargo instead of downloading
      --from-local <path>   Install from an already-built local agent-wiki binary
      --no-verify           Skip post-install MCP stdio smoke verification
      --uninstall           Remove installed agent-wiki binary
  -h, --help                Show this help message

EXAMPLES:
  # Install binary only
  curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh | sh

  # Install binary and auto-register into all detected AI coding clients
  curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh | sh -s -- --client auto

  # Install binary and configure Claude Code + Cursor with the 12-tool Core MCP profile
  curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh | sh -s -- --client claude,cursor --profile core
EOF
}

parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            -v|--version)
                [ "$#" -ge 2 ] || die "Missing value for $1"
                VERSION="$2"
                shift 2
                ;;
            -d|--dir)
                [ "$#" -ge 2 ] || die "Missing value for $1"
                INSTALL_DIR="$2"
                shift 2
                ;;
            --system)
                SYSTEM_INSTALL=1
                shift
                ;;
            -p|--profile|--mcp-profile)
                [ "$#" -ge 2 ] || die "Missing value for $1"
                MCP_PROFILE="$2"
                shift 2
                ;;
            -c|--client|--clients)
                [ "$#" -ge 2 ] || die "Missing value for $1"
                MCP_CLIENTS="$2"
                shift 2
                ;;
            --db)
                [ "$#" -ge 2 ] || die "Missing value for $1"
                DB_PATH="$2"
                shift 2
                ;;
            --from-source)
                FROM_SOURCE=1
                shift
                ;;
            --from-local)
                [ "$#" -ge 2 ] || die "Missing value for $1"
                LOCAL_BIN="$2"
                shift 2
                ;;
            --no-verify)
                NO_VERIFY=1
                shift
                ;;
            --uninstall)
                UNINSTALL=1
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "Unknown option: $1 (run with --help for usage)"
                ;;
        esac
    done
}

validate_profile() {
    case "$MCP_PROFILE" in
        core|dev|full) ;;
        *)
            die "Invalid --profile '$MCP_PROFILE'. Expected: core, dev, or full."
            ;;
    esac
}

resolve_install_dir() {
    if [ -n "$INSTALL_DIR" ]; then
        return
    fi
    if [ "$SYSTEM_INSTALL" -eq 1 ]; then
        INSTALL_DIR="/usr/local/bin"
    else
        INSTALL_DIR="${HOME}/.local/bin"
    fi
}

has_cmd() {
    command -v "$1" >/dev/null 2>&1
}

download_file() {
    url="$1"
    dest="$2"
    if has_cmd curl; then
        curl -fsSL --retry 3 --retry-delay 1 "$url" -o "$dest"
    elif has_cmd wget; then
        wget -qO "$dest" "$url"
    else
        die "Neither 'curl' nor 'wget' is installed. Please install one and retry."
    fi
}

detect_target() {
    os_raw="$(uname -s)"
    arch_raw="$(uname -m)"

    case "$os_raw" in
        Linux)   OS="linux" ;;
        Darwin)  OS="darwin" ;;
        MINGW*|MSYS*|CYGWIN*)
            die "Detected Windows ($os_raw). Use PowerShell instead: irm ${RAW_URL}/install.ps1 | iex"
            ;;
        *)
            die "Unsupported operating system: $os_raw"
            ;;
    esac

    case "$arch_raw" in
        x86_64|amd64)   ARCH="x86_64" ;;
        aarch64|arm64)  ARCH="aarch64" ;;
        *)
            die "Unsupported CPU architecture: $arch_raw"
            ;;
    esac

    case "${OS}-${ARCH}" in
        linux-x86_64)   TARGET="x86_64-unknown-linux-gnu" ;;
        linux-aarch64)  TARGET="aarch64-unknown-linux-gnu" ;;
        darwin-aarch64) TARGET="aarch64-apple-darwin" ;;
        darwin-x86_64)  TARGET="x86_64-apple-darwin" ;;
        *)              die "Unsupported platform combination: ${OS}-${ARCH}" ;;
    esac
}

resolve_version() {
    if [ "$VERSION" != "latest" ]; then
        case "$VERSION" in
            v*) ;;
            *)  VERSION="v${VERSION}" ;;
        esac
        return
    fi

    resolved=""
    # Primary: follow /releases/latest redirect (avoids GitHub API rate limits)
    if has_cmd curl; then
        eff_url="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "${REPO_URL}/releases/latest" 2>/dev/null || true)"
        case "$eff_url" in
            */releases/tag/*)
                resolved="${eff_url##*/releases/tag/}"
                ;;
        esac
    fi

    # Fallback: GitHub API JSON
    if [ -z "$resolved" ]; then
        api_json="${TMP_DIR}/latest_release.json"
        if download_file "https://api.github.com/repos/${REPO_OWNER}/${REPO_NAME}/releases/latest" "$api_json" 2>/dev/null; then
            resolved="$(sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$api_json" | head -n 1)"
        fi
    fi

    if [ -z "$resolved" ]; then
        if [ "$FROM_SOURCE" -eq 1 ]; then
            VERSION="main"
            return
        fi
        die "Could not resolve latest release tag from GitHub. Pass --version vX.Y.Z or --from-source."
    fi

    VERSION="$resolved"
}

compute_sha256() {
    file="$1"
    if has_cmd sha256sum; then
        sha256sum "$file" | awk '{print $1}'
    elif has_cmd shasum; then
        shasum -a 256 "$file" | awk '{print $1}'
    elif has_cmd openssl; then
        openssl dgst -sha256 "$file" | awk '{print $NF}'
    else
        printf ''
    fi
}

try_download_prebuilt() {
    archive_name="${BIN_NAME}-${VERSION}-${TARGET}.tar.gz"
    archive_url="${REPO_URL}/releases/download/${VERSION}/${archive_name}"
    sha_url="${archive_url}.sha256"
    archive_path="${TMP_DIR}/${archive_name}"
    sha_path="${TMP_DIR}/${archive_name}.sha256"

    log "Downloading prebuilt binary (${VERSION}, ${TARGET})..."
    if ! download_file "$archive_url" "$archive_path" 2>/dev/null; then
        warn "No prebuilt archive found at ${archive_url}."
        return 1
    fi

    if download_file "$sha_url" "$sha_path" 2>/dev/null; then
        expected="$(awk '{print $1}' "$sha_path" | tr -d '\r\n')"
        actual="$(compute_sha256 "$archive_path")"
        if [ -n "$actual" ] && [ -n "$expected" ]; then
            if [ "$actual" != "$expected" ]; then
                die "SHA-256 verification failed for ${archive_name}! Expected ${expected}, got ${actual}."
            fi
            log "Verified SHA-256 checksum (${actual})."
        else
            warn "No sha256 tool found; skipped checksum check."
        fi
    else
        warn "Checksum file ${archive_name}.sha256 not found; continuing without checksum verification."
    fi

    extract_dir="${TMP_DIR}/extract"
    mkdir -p "$extract_dir"
    tar -xzf "$archive_path" -C "$extract_dir"

    found_bin="$(find "$extract_dir" -type f -name "$BIN_NAME" | head -n 1)"
    if [ -z "$found_bin" ]; then
        die "Downloaded archive did not contain '${BIN_NAME}' binary."
    fi

    STAGED_BIN="$found_bin"
    return 0
}

find_rust_builder() {
    if has_cmd forge; then
        printf 'forge'
        return 0
    fi
    if has_cmd cargo; then
        printf 'cargo'
        return 0
    fi
    if [ -x "${HOME}/.cargo/bin/forge" ]; then
        printf '%s' "${HOME}/.cargo/bin/forge"
        return 0
    fi
    if [ -x "${HOME}/.cargo/bin/cargo" ]; then
        printf '%s' "${HOME}/.cargo/bin/cargo"
        return 0
    fi
    return 1
}

build_from_source() {
    builder="$(find_rust_builder || true)"
    if [ -z "$builder" ]; then
        die "No prebuilt binary available for ${TARGET} and neither 'forge' nor 'cargo' was found. Install Rust via https://rustup.rs and re-run."
    fi
    if ! has_cmd git; then
        die "'git' is required for source builds. Please install git and retry."
    fi

    src_dir="${TMP_DIR}/src"
    log "Building ${BIN_NAME} from source (${VERSION}) using ${builder} (zero external crates)..."
    if [ "$VERSION" = "main" ] || [ "$VERSION" = "latest" ]; then
        git clone --depth 1 "${REPO_URL}.git" "$src_dir"
    else
        if ! git clone --depth 1 --branch "$VERSION" "${REPO_URL}.git" "$src_dir" 2>/dev/null; then
            warn "Tag '${VERSION}' not found in git; falling back to default branch."
            git clone --depth 1 "${REPO_URL}.git" "$src_dir"
        fi
    fi

    (
        cd "$src_dir"
        "$builder" build --release --bin "$BIN_NAME"
    )

    built_bin="${src_dir}/target/release/${BIN_NAME}"
    [ -x "$built_bin" ] || die "Source build succeeded but binary was not found at ${built_bin}."
    STAGED_BIN="$built_bin"
}

install_binary() {
    src_bin="$1"
    mkdir -p "$INSTALL_DIR" || die "Cannot create install directory: ${INSTALL_DIR} (try --dir ~/.local/bin or run with sudo for --system)"
    if [ ! -w "$INSTALL_DIR" ]; then
        die "Install directory '${INSTALL_DIR}' is not writable. Use --dir ~/.local/bin or run with elevated privileges."
    fi

    dest_bin="${INSTALL_DIR}/${BIN_NAME}"
    tmp_dest="${INSTALL_DIR}/.${BIN_NAME}.tmp.$$"

    cp "$src_bin" "$tmp_dest"
    chmod 0755 "$tmp_dest"
    mv -f "$tmp_dest" "$dest_bin"

    # Strip macOS quarantine flag so desktop MCP clients can spawn the binary cleanly.
    if [ "${OS:-}" = "darwin" ] && has_cmd xattr; then
        xattr -d com.apple.quarantine "$dest_bin" 2>/dev/null || true
    fi

    INSTALLED_BIN="$dest_bin"
    log "Installed ${BIN_NAME} -> ${INSTALLED_BIN}"
}

verify_mcp_binary() {
    if [ "$NO_VERIFY" -eq 1 ]; then
        return
    fi

    if ! "$INSTALLED_BIN" --help >/dev/null 2>&1; then
        die "Installed binary failed '--help' smoke test: ${INSTALLED_BIN}"
    fi

    smoke_db="${TMP_DIR}/mcp_smoke.json"
    smoke_out="${TMP_DIR}/mcp_smoke.out"
    printf '%s\n%s\n' \
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"agent-wiki-installer","version":"1.0"}}}' \
        '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' \
        | AGENT_WIKI_DB="$smoke_db" "$INSTALLED_BIN" mcp --profile "$MCP_PROFILE" >"$smoke_out" 2>/dev/null

    if ! grep -q '"protocolVersion"' "$smoke_out" || ! grep -q '"wiki_ask"' "$smoke_out"; then
        die "Installed binary failed MCP JSON-RPC initialize/tools/list verification."
    fi

    log "Verified MCP stdio server (profile=${MCP_PROFILE}, JSON-RPC initialize + tools/list OK)."
}

upsert_json_mcp_config() {
    cfg_path="$1"
    schema_kind="$2" # mcpServers | opencode
    default_db="$3"

    cfg_dir="$(dirname "$cfg_path")"
    mkdir -p "$cfg_dir"

    if [ -f "$cfg_path" ]; then
        cp "$cfg_path" "${cfg_path}.bak"
    fi

    if has_cmd python3; then
        python3 - "$cfg_path" "$schema_kind" "$INSTALLED_BIN" "$MCP_PROFILE" "$default_db" <<'PY'
import json
import os
import sys

cfg_path, schema_kind, bin_path, profile, db_path = sys.argv[1:6]
data = {}
if os.path.exists(cfg_path):
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = fh.read().strip()
        if raw:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise SystemExit(f"Expected JSON object in {cfg_path}")

if schema_kind == "opencode":
    mcp = data.setdefault("mcp", {})
    if not isinstance(mcp, dict):
        raise SystemExit(f"Expected 'mcp' object in {cfg_path}")
    entry = {
        "type": "local",
        "command": [bin_path, "mcp", "--profile", profile],
        "enabled": True,
    }
    if db_path:
        entry["environment"] = {"AGENT_WIKI_DB": db_path}
    mcp["agent-wiki"] = entry
else:
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise SystemExit(f"Expected 'mcpServers' object in {cfg_path}")
    entry = {
        "command": bin_path,
        "args": ["mcp", "--profile", profile],
    }
    if db_path:
        entry["env"] = {"AGENT_WIKI_DB": db_path}
    servers["agent-wiki"] = entry

tmp_path = cfg_path + ".tmp"
with open(tmp_path, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2)
    fh.write("\n")
os.replace(tmp_path, cfg_path)
PY
        return 0
    fi

    if has_cmd jq; then
        if [ ! -f "$cfg_path" ] || [ ! -s "$cfg_path" ]; then
            printf '{}\n' > "$cfg_path"
        fi
        tmp_json="${cfg_path}.tmp"
        if [ "$schema_kind" = "opencode" ]; then
            if [ -n "$default_db" ]; then
                jq --arg bin "$INSTALLED_BIN" --arg prof "$MCP_PROFILE" --arg db "$default_db" \
                    '.mcp = ((.mcp // {}) + {"agent-wiki": {"type": "local", "command": [$bin, "mcp", "--profile", $prof], "enabled": true, "environment": {"AGENT_WIKI_DB": $db}}})' \
                    "$cfg_path" > "$tmp_json"
            else
                jq --arg bin "$INSTALLED_BIN" --arg prof "$MCP_PROFILE" \
                    '.mcp = ((.mcp // {}) + {"agent-wiki": {"type": "local", "command": [$bin, "mcp", "--profile", $prof], "enabled": true}})' \
                    "$cfg_path" > "$tmp_json"
            fi
        else
            if [ -n "$default_db" ]; then
                jq --arg bin "$INSTALLED_BIN" --arg prof "$MCP_PROFILE" --arg db "$default_db" \
                    '.mcpServers = ((.mcpServers // {}) + {"agent-wiki": {"command": $bin, "args": ["mcp", "--profile", $prof], "env": {"AGENT_WIKI_DB": $db}}})' \
                    "$cfg_path" > "$tmp_json"
            else
                jq --arg bin "$INSTALLED_BIN" --arg prof "$MCP_PROFILE" \
                    '.mcpServers = ((.mcpServers // {}) + {"agent-wiki": {"command": $bin, "args": ["mcp", "--profile", $prof]}})' \
                    "$cfg_path" > "$tmp_json"
            fi
        fi
        mv -f "$tmp_json" "$cfg_path"
        return 0
    fi

    if has_cmd node; then
        node -e '
const fs = require("fs");
const [cfgPath, schemaKind, binPath, profile, dbPath] = process.argv.slice(1);
let data = {};
if (fs.existsSync(cfgPath)) {
  const raw = fs.readFileSync(cfgPath, "utf8").trim();
  if (raw) data = JSON.parse(raw);
}
if (schemaKind === "opencode") {
  data.mcp = data.mcp || {};
  const entry = { type: "local", command: [binPath, "mcp", "--profile", profile], enabled: true };
  if (dbPath) entry.environment = { AGENT_WIKI_DB: dbPath };
  data.mcp["agent-wiki"] = entry;
} else {
  data.mcpServers = data.mcpServers || {};
  const entry = { command: binPath, args: ["mcp", "--profile", profile] };
  if (dbPath) entry.env = { AGENT_WIKI_DB: dbPath };
  data.mcpServers["agent-wiki"] = entry;
}
fs.writeFileSync(cfgPath + ".tmp", JSON.stringify(data, null, 2) + "\n");
fs.renameSync(cfgPath + ".tmp", cfgPath);
' "$cfg_path" "$schema_kind" "$INSTALLED_BIN" "$MCP_PROFILE" "$default_db"
        return 0
    fi

    warn "Need 'python3', 'jq', or 'node' to safely merge JSON config at ${cfg_path}. Skipping automatic edit."
    return 1
}

upsert_codex_toml() {
    cfg_path="$1"
    default_db="$2"

    cfg_dir="$(dirname "$cfg_path")"
    mkdir -p "$cfg_dir"
    if [ -f "$cfg_path" ]; then
        cp "$cfg_path" "${cfg_path}.bak"
    fi

    tmp_toml="${cfg_path}.tmp"
    if [ -f "$cfg_path" ]; then
        awk '
            /^\[mcp_servers\.("agent-wiki"|agent-wiki)(\.env)?\][[:space:]]*$/ { skip = 1; next }
            /^\[/ { if (skip) skip = 0 }
            !skip { print }
        ' "$cfg_path" > "$tmp_toml"
    else
        : > "$tmp_toml"
    fi

    {
        if [ -s "$tmp_toml" ]; then
            printf '\n'
        fi
        printf '[mcp_servers."agent-wiki"]\n'
        printf 'command = "%s"\n' "$INSTALLED_BIN"
        printf 'args = ["mcp", "--profile", "%s"]\n' "$MCP_PROFILE"
        if [ -n "$default_db" ]; then
            printf '\n[mcp_servers."agent-wiki".env]\n'
            printf 'AGENT_WIKI_DB = "%s"\n' "$default_db"
        fi
    } >> "$tmp_toml"

    mv -f "$tmp_toml" "$cfg_path"
}

claude_desktop_config_path() {
    if [ "${OS:-}" = "darwin" ]; then
        printf '%s/Library/Application Support/Claude/claude_desktop_config.json' "$HOME"
    else
        printf '%s/Claude/claude_desktop_config.json' "${XDG_CONFIG_HOME:-$HOME/.config}"
    fi
}

configure_single_client() {
    client="$1"
    case "$client" in
        claude|claude-code)
            if has_cmd claude && [ -z "${AGENT_WIKI_NO_CLIENT_CLI:-}" ]; then
                claude mcp remove -s user agent-wiki </dev/null >/dev/null 2>&1 || true
                if [ -n "$DB_PATH" ]; then
                    claude mcp add -s user -e "AGENT_WIKI_DB=${DB_PATH}" agent-wiki -- "$INSTALLED_BIN" mcp --profile "$MCP_PROFILE" </dev/null
                else
                    claude mcp add -s user agent-wiki -- "$INSTALLED_BIN" mcp --profile "$MCP_PROFILE" </dev/null
                fi
                log "Registered MCP server in Claude Code via 'claude mcp add'."
            else
                cfg="${HOME}/.claude.json"
                if upsert_json_mcp_config "$cfg" "mcpServers" "$DB_PATH"; then
                    log "Registered MCP server in Claude Code config -> ${cfg}"
                fi
            fi
            ;;
        claude-desktop)
            cfg="$(claude_desktop_config_path)"
            # Desktop GUI apps often launch with CWD=/, so default to a writable store in $HOME.
            gui_db="${DB_PATH:-${HOME}/.agent_wiki/store.json}"
            if upsert_json_mcp_config "$cfg" "mcpServers" "$gui_db"; then
                log "Registered MCP server in Claude Desktop -> ${cfg}"
            fi
            ;;
        cursor)
            cfg="${HOME}/.cursor/mcp.json"
            if upsert_json_mcp_config "$cfg" "mcpServers" "$DB_PATH"; then
                log "Registered MCP server in Cursor -> ${cfg}"
            fi
            ;;
        windsurf)
            cfg="${HOME}/.codeium/windsurf/mcp_config.json"
            if upsert_json_mcp_config "$cfg" "mcpServers" "$DB_PATH"; then
                log "Registered MCP server in Windsurf -> ${cfg}"
            fi
            ;;
        opencode)
            cfg="${XDG_CONFIG_HOME:-$HOME/.config}/opencode/opencode.json"
            if upsert_json_mcp_config "$cfg" "opencode" "$DB_PATH"; then
                log "Registered MCP server in OpenCode -> ${cfg}"
            fi
            ;;
        codex)
            if has_cmd codex && [ -z "${AGENT_WIKI_NO_CLIENT_CLI:-}" ]; then
                codex mcp remove agent-wiki </dev/null >/dev/null 2>&1 || true
                if [ -n "$DB_PATH" ]; then
                    codex mcp add agent-wiki --env "AGENT_WIKI_DB=${DB_PATH}" -- "$INSTALLED_BIN" mcp --profile "$MCP_PROFILE" </dev/null
                else
                    codex mcp add agent-wiki -- "$INSTALLED_BIN" mcp --profile "$MCP_PROFILE" </dev/null
                fi
                log "Registered MCP server in Codex CLI via 'codex mcp add'."
            else
                cfg="${HOME}/.codex/config.toml"
                upsert_codex_toml "$cfg" "$DB_PATH"
                log "Registered MCP server in Codex config -> ${cfg}"
            fi
            ;;
        *)
            warn "Unknown MCP client '${client}'. Supported: claude, claude-desktop, cursor, codex, opencode, windsurf, auto, all, none."
            ;;
    esac
}

configure_clients() {
    case "$MCP_CLIENTS" in
        ""|none)
            return
            ;;
        all)
            for c in claude claude-desktop cursor codex opencode windsurf; do
                configure_single_client "$c"
            done
            return
            ;;
        auto)
            matched=0
            if has_cmd claude || [ -f "${HOME}/.claude.json" ]; then
                configure_single_client "claude"
                matched=1
            fi
            cd_cfg="$(claude_desktop_config_path)"
            if [ -d "$(dirname "$cd_cfg")" ]; then
                configure_single_client "claude-desktop"
                matched=1
            fi
            if [ -d "${HOME}/.cursor" ]; then
                configure_single_client "cursor"
                matched=1
            fi
            if has_cmd codex || [ -d "${HOME}/.codex" ]; then
                configure_single_client "codex"
                matched=1
            fi
            if has_cmd opencode || [ -d "${XDG_CONFIG_HOME:-$HOME/.config}/opencode" ]; then
                configure_single_client "opencode"
                matched=1
            fi
            if [ -d "${HOME}/.codeium/windsurf" ]; then
                configure_single_client "windsurf"
                matched=1
            fi
            if [ "$matched" -eq 0 ]; then
                log "No existing AI MCP clients detected for '--client auto'."
            fi
            return
            ;;
    esac

    old_ifs="$IFS"
    IFS=","
    for c in $MCP_CLIENTS; do
        IFS="$old_ifs"
        trimmed="$(printf '%s' "$c" | tr -d '[:space:]')"
        if [ -n "$trimmed" ]; then
            configure_single_client "$trimmed"
        fi
        IFS=","
    done
    IFS="$old_ifs"
}

print_path_hint() {
    case ":${PATH:-}:" in
        *":${INSTALL_DIR}:"*)
            return
            ;;
    esac

    shell_name="$(basename "${SHELL:-sh}")"
    case "$shell_name" in
        zsh)  rc_file="~/.zshrc" ;;
        bash) rc_file="~/.bashrc" ;;
        fish)
            printf '\nAdd %s to your PATH:\n  fish_add_path "%s"\n' "$INSTALL_DIR" "$INSTALL_DIR"
            return
            ;;
        *)    rc_file="~/.profile" ;;
    esac

    printf '\nAdd %s to your PATH:\n' "$INSTALL_DIR"
    printf '  export PATH="%s:$PATH"\n' "$INSTALL_DIR"
    printf '  echo '\''export PATH="%s:$PATH"'\'' >> %s\n' "$INSTALL_DIR" "$rc_file"
}

print_next_steps() {
    printf '\n'
    printf 'agent-wiki MCP server is installed at:\n'
    printf '  %s\n\n' "$INSTALLED_BIN"

    if [ "$MCP_CLIENTS" = "none" ] || [ -z "$MCP_CLIENTS" ]; then
        printf 'MCP server config (copy into Claude Desktop / Cursor / Windsurf / Claude Code):\n'
        printf '{\n'
        printf '  "mcpServers": {\n'
        printf '    "agent-wiki": {\n'
        printf '      "command": "%s",\n' "$INSTALLED_BIN"
        printf '      "args": ["mcp", "--profile", "%s"]\n' "$MCP_PROFILE"
        printf '    }\n'
        printf '  }\n'
        printf '}\n\n'
        printf 'Or auto-register into your AI clients:\n'
        printf '  curl -fsSL %s/install.sh | sh -s -- --client auto\n' "$RAW_URL"
        printf '  # Supported clients: claude, claude-desktop, cursor, codex, opencode, windsurf, all\n'
    fi

    printf '\nQuick start:\n'
    printf '  %s --help\n' "$BIN_NAME"
    printf '  %s mcp --profile %s               # stdio MCP server\n' "$BIN_NAME" "$MCP_PROFILE"
    printf '  %s mcp-http --profile %s          # Streamable HTTP MCP server (127.0.0.1:7879)\n' "$BIN_NAME" "$MCP_PROFILE"
    printf '  %s setup claude --dir .           # sync workspace + hooks + skills\n' "$BIN_NAME"
    print_path_hint
}

do_uninstall() {
    target_bin="${INSTALL_DIR}/${BIN_NAME}"
    if [ -f "$target_bin" ]; then
        rm -f "$target_bin"
        log "Removed ${target_bin}"
    else
        warn "No binary found at ${target_bin}"
    fi
    log "If you registered agent-wiki in an MCP client, remove the 'agent-wiki' entry from its config."
}

main() {
    parse_args "$@"
    validate_profile
    resolve_install_dir

    if [ "$UNINSTALL" -eq 1 ]; then
        do_uninstall
        exit 0
    fi

    TMP_DIR="$(mktemp -d 2>/dev/null || mktemp -d -t agent-wiki-install)"

    if [ -n "$LOCAL_BIN" ]; then
        [ -f "$LOCAL_BIN" ] || die "Local binary not found: ${LOCAL_BIN}"
        OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
        STAGED_BIN="$LOCAL_BIN"
        log "Installing from local binary: ${LOCAL_BIN}"
    else
        detect_target
        resolve_version
        if [ "$FROM_SOURCE" -eq 1 ]; then
            build_from_source
        else
            if ! try_download_prebuilt; then
                log "Falling back to building from source..."
                build_from_source
            fi
        fi
    fi

    install_binary "$STAGED_BIN"
    verify_mcp_binary
    configure_clients
    print_next_steps
}

main "$@"
