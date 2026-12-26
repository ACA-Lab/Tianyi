"""Run the 61-frame FancyVideo pipeline with the MLU xFormers kernels."""

import packaging
import pkg_resources
from transformers.tokenization_utils_base import AddedToken

from tianyi.platforms.MLU_590.precision import set_precision


def token_content(token):
    return token.content


if __name__ == "__main__":
    set_precision()
    # Transformers 4.25's Python fallback lacks the native token string conversion.
    AddedToken.__str__ = token_content
    pkg_resources.packaging = packaging
    from tianyi.models.fancyvideo_i2v.infer import main

    main()
