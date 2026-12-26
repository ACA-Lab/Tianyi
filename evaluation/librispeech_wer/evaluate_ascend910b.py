"""Measure LibriSpeech test-clean word error rate on Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "librispeech_wer",
        ["wav2vec2_base_960h"],
        "librispeech-wer",
        python_paths={"wav2vec2_base_960h": "/opt/sd15"},
    )
