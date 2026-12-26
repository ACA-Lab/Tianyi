from functools import partial

from tianyi.models.realism_detailer_kontext_lora.infer import (
    load_pipeline,
    portrait_crop,
)
from tianyi.platforms.Ascend_910B.kontext import main

if __name__ == "__main__":
    main(
        "realism_detailer_kontext_lora",
        loader=partial(load_pipeline, offload=False),
        prepare_image=portrait_crop,
    )
