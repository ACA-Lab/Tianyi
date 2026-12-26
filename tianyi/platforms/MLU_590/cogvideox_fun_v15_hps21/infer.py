"""Generate videos with CogVideoX-Fun V1.5 HPS2.1 on MLU590."""

from pathlib import Path

from tianyi.models.cogvideox_fun_inpaint import generate
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/cogvideox_fun_v15_hps21/config.json"
)

if __name__ == "__main__":
    set_precision()
    generate(CONFIG, image_conditioned=False, device="mlu:0")
