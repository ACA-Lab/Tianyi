"""Generate 128 × 128 portraits with the Obama DDPM on MetaX C500."""

from pathlib import Path

from diffusers import DDPMPipeline

from tianyi.models.obama_ddpm import infer
from tianyi.models.unconditional_ddpm import run_cli


class PortraitDDPM(DDPMPipeline):
    @classmethod
    def from_pretrained(cls, repo, **kwargs):
        local = Path("/assets/obama_ddpm")
        return super().from_pretrained(local if local.is_dir() else repo, **kwargs)


if __name__ == "__main__":
    run_cli(Path(infer.__file__).with_name("config.json"), pipeline_class=PortraitDDPM)
