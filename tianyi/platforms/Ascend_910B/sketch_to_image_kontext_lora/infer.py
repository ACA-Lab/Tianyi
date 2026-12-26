from functools import partial

from tianyi.models.kontext_dev.kohya import load_kohya_pipeline
from tianyi.platforms.Ascend_910B.kontext import main

if __name__ == "__main__":
    main(
        "sketch_to_image_kontext_lora",
        loader=partial(load_kohya_pipeline, offload=False),
    )
