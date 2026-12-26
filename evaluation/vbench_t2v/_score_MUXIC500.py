"""Run VBench T2V scoring with the MetaX runtime."""

from collections import OrderedDict
from functools import wraps

import torch
from transformers import modeling_utils, pytorch_utils

from evaluation.vbench_t2v._score import main


def raise_grit_error(detect):
    @wraps(detect)
    def checked(*args, **kwargs):
        try:
            return detect(*args, **kwargs)
        except ZeroDivisionError as exc:
            raise RuntimeError("GRIT could not score the frame") from exc

    return checked


def detect_objects(model, frames):
    predictions = []
    with torch.no_grad():
        for frame in frames if isinstance(frames, list) else frames.numpy():
            result = model.run_caption_tensor(frame)
            predictions.append(set(result[0][0][2]) if result[0] else set())
    return predictions


def configure():
    # Tag2Text and GRIT use the names exposed by the archived Transformers.
    modeling_utils.apply_chunking_to_forward = pytorch_utils.apply_chunking_to_forward
    modeling_utils.find_pruneable_heads_and_indices = (
        pytorch_utils.find_pruneable_heads_and_indices
    )
    modeling_utils.prune_linear_layer = pytorch_utils.prune_linear_layer

    from vbench import color, object_class

    object_class.get_dect_from_grit = detect_objects
    color.get_dect_from_grit = raise_grit_error(color.get_dect_from_grit)


if __name__ == "__main__":
    with torch.serialization.safe_globals([(OrderedDict, "typing.OrderedDict")]):
        main(configure=configure)
