"""Generate a reference-conditioned image with XLabs FLUX IP-Adapter v2 on C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.xlabs_flux_ip_adapter_v2 import infer

if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        infer.generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
