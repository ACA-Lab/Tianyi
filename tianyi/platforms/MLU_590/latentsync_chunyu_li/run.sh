#!/usr/bin/env bash
set -eu

platform=$(cd "$(dirname "$0")/.." && pwd)
exec "$platform/latentsync/run.sh" "$@"
