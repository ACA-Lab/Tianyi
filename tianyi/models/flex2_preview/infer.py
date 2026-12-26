"""Generate text-to-image previews with the author's Flex.2 ComfyUI graph."""

import asyncio
import importlib.util
import json
import sys
from copy import deepcopy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PIL import Image

from tianyi.models.comfy_video import prepare_workspace
from tianyi.models.text_to_image import run_cli

ROOT = Path(__file__).resolve().parent
PLUGIN = Path("/opt/tianyi/flextools/nodes/ComfyUI-FlexTools/__init__.py")


class LocalServer:
    client_id = None
    last_node_id = None

    def send_sync(self, *_args):
        pass


def load_pipeline(
    config, *, directory, comfy_root, configure_device, workflow=ROOT / "workflow.json"
):
    prepare_workspace(directory, config["models"])
    sys.path.insert(0, str(comfy_root))
    from comfy.cli_args import args

    args.base_directory = str(directory)
    if configure_device is not None:
        configure_device()

    import execution
    import nodes

    asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))

    spec = importlib.util.spec_from_file_location("tianyi_flextools", PLUGIN)
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = plugin
    spec.loader.exec_module(plugin)
    nodes.NODE_CLASS_MAPPINGS.update(plugin.NODE_CLASS_MAPPINGS)
    graph = json.loads(workflow.read_text())
    executor = execution.PromptExecutor(
        LocalServer(), cache_args={"lru": 0, "ram": 16.0, "ram_inactive": 0.0}
    )
    return executor, graph, directory / "output"


def generate_image(pipeline, prompt, *, seed):
    executor, template, output = pipeline
    graph = deepcopy(template)
    prefix = uuid4().hex
    graph["4"]["inputs"]["text"] = prompt
    graph["8"]["inputs"]["seed"] = seed
    graph["10"]["inputs"]["filename_prefix"] = prefix
    executor.execute(graph, prefix, {}, ["10"])
    if not executor.success:
        raise RuntimeError(executor.status_messages)
    (image,) = executor.history_result["outputs"]["10"]["images"]
    with Image.open(output / image["subfolder"] / image["filename"]) as result:
        return result.copy()


def main(comfy_root=Path("/opt/ComfyUI"), configure_device=None):
    with TemporaryDirectory(prefix="flex2-") as directory:
        load = partial(
            load_pipeline,
            directory=Path(directory),
            comfy_root=comfy_root,
            configure_device=configure_device,
        )
        run_cli(load, ROOT / "config.json", __doc__, generate=generate_image)


if __name__ == "__main__":
    main()
