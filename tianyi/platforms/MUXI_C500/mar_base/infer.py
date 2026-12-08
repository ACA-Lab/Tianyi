"""Sample ImageNet classes with MAR-Base on MetaX C500."""

from tianyi.models.imagenet_sampling import main
from tianyi.models.mar_base.infer import generate, load_model

if __name__ == "__main__":
    main(load_model, generate, __doc__)
