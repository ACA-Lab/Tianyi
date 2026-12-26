"""Evaluate FLUX.2 Klein illustration style transfer on MetaX C500."""

from functools import partial

from evaluation.omni_consistency.evaluate import main, render
from tianyi.platforms.MUXI_C500.klein_illustration_style_transfer.infer import (
    load_pipeline,
)

if __name__ == "__main__":
    main(partial(render, load=load_pipeline))
