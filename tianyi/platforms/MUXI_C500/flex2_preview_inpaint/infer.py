"""Edit images with the Flex.2-preview ComfyUI workflow on MetaX C500."""

import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.flex2_preview_inpaint import infer
from tianyi.models.image_to_image import read_requests


class LocalServer:
    """ComfyUI executes the workflow locally without a browser client."""

    client_id = None
    last_node_id = None

    def send_sync(self, event, data, client_id=None):
        pass


def edit(requests):
    import execution
    import flextools
    import folder_paths
    import nodes
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage
    from utils.extra_config import load_extra_path_config

    from tianyi.platforms.MUXI_C500.flex2_preview_inpaint.vae import (
        VAEDecode,
        VAELoader,
    )

    nodes.NODE_CLASS_MAPPINGS.update(
        flextools.NODE_CLASS_MAPPINGS,
        EmptySD3LatentImage=EmptySD3LatentImage,
        VAELoader=VAELoader,
        VAEDecode=VAEDecode,
    )
    root = Path(infer.__file__).parent
    config = json.loads((root / "config.json").read_text())
    workflow = (root / "workflow.json").read_text()
    with TemporaryDirectory(prefix="flex2-") as temporary:
        work = Path(temporary)
        infer.prepare_workspace(work, config["models"])
        load_extra_path_config(str(work / "paths.yaml"))
        folder_paths.set_input_directory(str(work / "input"))
        folder_paths.set_output_directory(str(work / "output"))
        executor = execution.PromptExecutor(
            LocalServer(), cache_args={"lru": 0, "ram": 16.0, "ram_inactive": 0.0}
        )
        for index, request in enumerate(requests):
            source, mask = infer.stage_inputs(work / "input", request, index)
            graph = json.loads(workflow)
            graph["11"]["inputs"]["image"] = source
            graph["12"]["inputs"]["image"] = mask
            graph["4"]["inputs"]["text"] = request["prompt"]
            graph["8"]["inputs"]["seed"] = request["seed"]
            prefix = f"edit-{index:03d}"
            graph["10"]["inputs"]["filename_prefix"] = prefix
            executor.execute(graph, prefix, execute_outputs=["10"])
            if not executor.success:
                raise RuntimeError(executor.status_messages[-1])
            (image,) = (work / "output").glob(f"{prefix}_*.png")
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            image.replace(output)


def main():
    requests = read_requests(__doc__)
    # Recycle ComfyUI after four edits to release the cached model buffers.
    context = multiprocessing.get_context("spawn")
    for start in range(0, len(requests), 4):
        worker = context.Process(target=edit, args=(requests[start : start + 4],))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(worker.exitcode)


if __name__ == "__main__":
    main()
