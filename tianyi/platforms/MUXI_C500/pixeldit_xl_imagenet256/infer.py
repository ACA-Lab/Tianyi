"""Sample 256 × 256 ImageNet classes with PixelDiT-XL on MetaX C500."""

from PIL import Image

from tianyi.models.imagenet_sampling import main
from tianyi.models.pixeldit_xl_imagenet256.infer import generate, load_model

if __name__ == "__main__":
    main(load_model, generate, __doc__, save=Image.Image.save)
