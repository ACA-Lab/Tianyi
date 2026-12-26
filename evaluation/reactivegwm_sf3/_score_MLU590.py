"""Score SF3 with the tensor resize used by the original DINO evaluation."""

import packaging
import packaging.version
import pkg_resources

from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.torchvision_resize import use_archived_resize

if __name__ == "__main__":
    pkg_resources.packaging = packaging
    set_precision()
    use_archived_resize()
    from .evaluate import main

    main(device="mlu:0", threads=4)
