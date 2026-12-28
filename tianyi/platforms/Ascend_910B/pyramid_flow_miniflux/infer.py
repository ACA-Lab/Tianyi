from pathlib import Path

from tianyi.models.pyramid_flow_miniflux import infer
from tianyi.platforms.Ascend_910B.pyramid_video import generate

if __name__ == "__main__":
    generate(Path(infer.__file__).with_name("config.json"))
