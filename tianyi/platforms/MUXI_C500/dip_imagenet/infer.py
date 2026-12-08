"""Generate ImageNet class-conditioned images with DiP on MetaX C500."""

from tianyi.models.dip_imagenet.infer import generate, load_model, save
from tianyi.models.imagenet_sampling import main

if __name__ == "__main__":
    main(load_model, generate, __doc__, save=save)
