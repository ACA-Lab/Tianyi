"""Run the native XLabs Realism LoRA sampler on MetaX C500."""

import torch

from tianyi.models.xlabs_flux_realism_lora.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
