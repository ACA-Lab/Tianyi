#!/usr/bin/env bash
set -euo pipefail

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
revision=8c7f8435091b08fe87f6a7609ea3960dc50fe8f0
curl -fsSL "https://raw.githubusercontent.com/ruwwww/waifu_diffusion/$revision/notebook.ipynb" -o "$work/notebook.ipynb"
python - "$work" <<'PY'
import json
import sys
from pathlib import Path

work = Path(sys.argv[1])
cells = json.loads((work / "notebook.ipynb").read_text())["cells"]
architecture = "".join(cells[3]["source"])
sampler = "".join(cells[10]["source"]).split("\nengine = ", 1)[0]
(work / "waifu_jit.py").write_text(f"{architecture}\n\nfrom skimage import color\n{sampler}")
PY
module=${TIANYI_INFER_MODULE:-tianyi.models.ruwwww_waifu_diffusion.infer}
PYTHONPATH="$work${PYTHONPATH:+:$PYTHONPATH}" python -m "$module" "$@"
