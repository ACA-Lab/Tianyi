"""Generate reference-conditioned portraits with IP-Adapter FaceID on C500."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.image_to_image import run_cli
from tianyi.models.ip_adapter_faceid.infer import generate, load_pipeline

if __name__ == "__main__":
    config = Path(__file__).parents[3] / "models/ip_adapter_faceid/config.json"
    with TemporaryDirectory(prefix="faceid-") as directory:
        load = partial(
            load_pipeline,
            face_root=Path(directory),
            providers=("CPUExecutionProvider",),
            face_context=-1,
        )
        run_cli(load, generate, config, __doc__)
