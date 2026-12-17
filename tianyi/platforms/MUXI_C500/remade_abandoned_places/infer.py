"""Generate a Remade Abandoned Places clip with Wan2.1 on one MetaX C500."""

from pathlib import Path

import transformers

from tianyi.platforms.MUXI_C500.remade_pixar.infer import place_transformer

if __name__ == "__main__":
    transformers.utils.import_utils.is_flash_attn_2_available = lambda: False
    transformers.utils.is_flash_attn_2_available = lambda: False

    from tianyi.models.remade_wan_t2v import run_adapter

    model_dir = Path(__file__).resolve().parents[3] / "models/remade_abandoned_places"
    run_adapter(model_dir, __doc__, shard=place_transformer)
