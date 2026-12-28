from pathlib import Path

from tianyi.models.ziyaad_pyramid_flow_sd3 import infer
from tianyi.platforms.Ascend_910B.pyramid_video import generate

if __name__ == "__main__":
    generate(Path(infer.__file__).with_name("config.json"), infer.JitteredPyramidFlow)
