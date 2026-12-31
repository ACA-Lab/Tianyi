#!/bin/bash
set -eu
exec bash "$(dirname "$0")/generate.sh" 100 "$1"
