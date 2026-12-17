"""Generate InfiniteYou portraits with BF16 CPU offload on MetaX C500."""

import diffusers.utils.import_utils as import_utils

if __name__ == "__main__":
    import_utils._flash_attn_available = False
    from tianyi.models.infiniteyou.infer import main

    main()
