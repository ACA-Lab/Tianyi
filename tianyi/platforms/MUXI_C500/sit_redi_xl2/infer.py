"""Sample ImageNet classes with SiT-ReDi XL/2 on MetaX C500."""

from tianyi.models.imagenet_sampling import main
from tianyi.models.sit_redi_xl2.infer import generate, load_model

if __name__ == "__main__":
    main(load_model, generate, __doc__)
