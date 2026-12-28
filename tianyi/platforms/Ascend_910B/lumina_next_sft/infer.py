"""Generate 1024-pixel images with Lumina-Next SFT on one 910B."""

from pathlib import Path

from tianyi.models.lumina_next_sft import infer
from tianyi.platforms.Ascend_910B.lumina_next_t2i.infer import main
from tianyi.platforms.Ascend_910B.noise import sfu_noise

if __name__ == "__main__":
    main(Path(infer.__file__).with_name("config.json"), __doc__, sfu_noise)
