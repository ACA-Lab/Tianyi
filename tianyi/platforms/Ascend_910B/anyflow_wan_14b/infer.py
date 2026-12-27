from diffusers.utils import export_to_video

from tianyi.models.anyflow_wan_14b import infer
from tianyi.platforms.Ascend_910B.anyflow import run

if __name__ == "__main__":
    run(infer, export_to_video)
