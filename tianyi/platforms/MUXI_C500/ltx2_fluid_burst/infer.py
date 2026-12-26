"""Generate a 65-frame LTX-2 Fluid Burst video with audio on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltx19_t2v import load_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx2_fluid_burst"


def fluid_burst(config):
    shared, graph = load_workflow(config)
    shared["custom_nodes"] = [
        shared["custom_nodes"],
        str(Path(__file__).resolve().with_name("nodes")),
    ]
    return shared, graph


if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "5",
        __doc__,
        load_workflow=fluid_burst,
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "distill.py",
            "ancestral.py",
        ),
    )
