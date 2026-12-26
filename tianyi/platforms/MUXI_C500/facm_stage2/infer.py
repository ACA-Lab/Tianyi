"""Sample ImageNet classes with FACM stage 2 on MetaX C500."""

from PIL import Image

from tianyi.models.facm_stage2.infer import generate, load_model
from tianyi.models.imagenet_sampling import main

if __name__ == "__main__":
    main(load_model, generate, __doc__, save=Image.Image.save)
