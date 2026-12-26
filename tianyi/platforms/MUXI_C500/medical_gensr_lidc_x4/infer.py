"""Upscale grayscale slices with Medical GenSR on MetaX C500."""

from tianyi.models.medical_gensr_lidc_x4.infer import load_model, upscale
from tianyi.models.sr_cli import main

if __name__ == "__main__":
    main(load_model, upscale, __doc__)
