#!/usr/bin/env bash
set -euo pipefail

bin=$1
mkdir -p "$bin"
curl -fsSL https://github.com/google/go-containerregistry/releases/download/v0.22.1/go-containerregistry_Linux_x86_64.tar.gz \
    | tar -xz -C "$bin" crane
curl -fsSL https://github.com/regclient/regclient/releases/download/v0.12.0/regctl-linux-amd64 -o "$bin/regctl"
chmod +x "$bin/regctl"
printf '%s\n' "$bin" >> "$GITHUB_PATH"
