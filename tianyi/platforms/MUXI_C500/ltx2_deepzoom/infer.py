"""Generate video with LTX-2 DeepZoom on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltx2_deepzoom import infer
from tianyi.models.ltx19_t2v import load_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "5",
        __doc__,
        load_workflow=load_workflow,
        server_args=(),
    )
