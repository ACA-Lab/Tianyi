"""Evaluate LaMa's masked reconstructions on the frozen ImgEdit50 subset."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="lama_imgedit", ascend=True, fast_processor_models={"lama_onnx"})
