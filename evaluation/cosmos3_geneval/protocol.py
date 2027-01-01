"""Shared Cosmos3 prompt selection and original GenEval seeds."""

from evaluation.geneval.evaluate import write_requests

# Keep the original seeds after skipping the prompt rejected by the model.
POSITIONS = tuple(i for i in range(100) if i != 73)


def write_paired_requests(directory, prompts):
    overrides = {
        str(i): {"seed": 42 + position} for i, position in enumerate(POSITIONS)
    }
    write_requests(directory, prompts, overrides=overrides)
