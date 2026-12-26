"""Run DreamOmni2 on MetaX C500."""

import diffusers
import transformers

if __name__ == "__main__":
    diffusers.utils.import_utils._flash_attn_available = False
    transformers.utils.import_utils.is_flash_attn_2_available = lambda: False
    transformers.utils.is_flash_attn_2_available = lambda: False

    from tianyi.models.dreamomni2.infer import main

    main()
