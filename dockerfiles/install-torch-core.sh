#!/bin/sh
set -eu

channel=$1
torch_version=$2
case "$torch_version" in
    *+"$channel") ;;
    *) echo "Torch wheel $torch_version does not match $channel" >&2; exit 1 ;;
esac

python -m pip install --no-cache-dir pip==25.0.1
python -m pip install --no-cache-dir \
    --find-links "https://download.pytorch.org/whl/$channel/torch/" "torch==$torch_version"
python -m pip check
python -c 'import sys, torch; assert torch.__version__ == sys.argv[1], torch.__version__' "$torch_version"
