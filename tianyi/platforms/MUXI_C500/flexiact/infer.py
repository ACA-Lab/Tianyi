"""Transfer the FlexiAct rotate action on MetaX C500."""

from functools import partial

from scripts import utils
from tianyi.models.flexiact.infer import main

if __name__ == "__main__":
    # The C500 torchvision build defaults to unfiltered tensor resizing.
    utils.resize = partial(utils.resize, antialias=True)
    main()
