"""Sample SiT-XL/2 with Internal Guidance on MetaX C500."""

from tianyi.models.imagenet_sampling import main
from tianyi.models.sit_xl_internal_guidance.infer import generate, load_model, save

if __name__ == "__main__":
    main(load_model, generate, __doc__, save=save)
