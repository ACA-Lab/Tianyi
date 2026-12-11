"""Generate images with FLUX.1 Schnell–Dev merged FP8 on MLU590."""

import asyncio
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_mlu  # noqa: F401

from tianyi.models.comfy_video import prepare_workspace, text_requests
from tianyi.platforms.MLU_590.flux_schnell_dev_merged_fp8.compat import (
    install_layout_compat,
    install_schema_compat,
)

MODEL = Path(__file__).resolve().parents[3] / "models/flux_schnell_dev_merged_fp8"


class LocalServer:
    client_id = None
    last_node_id = None

    def send_sync(self, *args, **kwargs):
        pass


def generate(requests, work):
    sys.argv = [sys.argv[0], "--disable-auto-launch"]
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    install_schema_compat()

    import execution
    import folder_paths
    import nodes

    for name in ("input", "output", "temp", "user"):
        getattr(folder_paths, f"set_{name}_directory")(str(work / name))
    folder_paths.add_model_folder_path(
        "checkpoints", str(work / "models/checkpoints"), is_default=True
    )
    asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
    install_layout_compat()
    executor = execution.PromptExecutor(LocalServer(), cache_args={"ram": 16.0})
    graph = json.loads((MODEL / "workflow.json").read_text())
    for index, request in enumerate(requests):
        prefix = f"image-{index:05d}"
        graph["2"]["inputs"]["text"] = request["prompt"]
        graph["5"]["inputs"]["seed"] = request["seed"]
        graph["7"]["inputs"]["filename_prefix"] = prefix
        executor.execute(graph, prefix, {}, ["7"])
        torch.mlu.synchronize()
        if not executor.success:
            raise RuntimeError(str(executor.status_messages))

        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        (source,) = (work / "output").glob(f"{prefix}_*.png")
        shutil.move(source, output)


def main():
    requests = text_requests(__doc__)
    config = json.loads((MODEL / "config.json").read_text())
    with TemporaryDirectory(prefix="flux-schnell-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        generate(requests, work)


if __name__ == "__main__":
    main()
