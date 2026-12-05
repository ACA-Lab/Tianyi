"""Generate LTX-2.3 Dev clips on MLU590 with the native ComfyUI graph."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from tianyi.models.comfy_video import (
    comfy_server,
    image_requests,
    prepare_workspace,
    save_output,
)


def main():
    requests = image_requests(__doc__)
    model = Path(__file__).resolve().parent
    config = json.loads((model / "config.json").read_text())
    graph = json.loads((model / "workflow.json").read_text())
    with TemporaryDirectory(prefix="ltx23-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        frontend = work / "web"
        frontend.mkdir()
        budget = work / "weight_budget"
        os.environ["TIANYI_LTX_WEIGHT_BUDGET"] = str(budget)
        with comfy_server(
            work, [*config["server_args"], "--front-end-root", frontend]
        ) as server:
            for index, request in enumerate(requests):
                # The measured first load reserves slightly more space for weights.
                budget_mib = 25983.01 if index == 0 else 25927.0
                budget.write_text(str(int(budget_mib * 1024**2)))
                name = f"input-{index:03d}.png"
                with Image.open(request["image"]) as source:
                    source.convert("RGB").save(work / "input" / name)
                graph["9100"]["inputs"]["image"] = name
                graph["5"]["inputs"]["text"] = request["prompt"]
                graph["12"]["inputs"]["noise_seed"] = request["seed"]
                graph["21"]["inputs"]["filename_prefix"] = f"video-{index:03d}"
                save_output(server, work, graph, request["output"])


if __name__ == "__main__":
    main()
