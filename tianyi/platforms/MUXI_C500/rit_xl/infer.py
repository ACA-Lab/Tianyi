"""Generate class-conditioned ImageNet images with RiT-XL/16 on MetaX C500."""

from tianyi.models.imagenet_sampling import main
from tianyi.models.rit_xl.infer import generate, load_model, save

if __name__ == "__main__":
    main(load_model, generate, __doc__, save=save)
