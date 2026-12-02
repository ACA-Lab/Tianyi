# NVIDIA A100 images

| Image | Runtime | Models and evaluations |
| --- | --- | --- |
| [a100-cu124](Dockerfile_a100_cu124) | CUDA 12.4 · Python 3.8 / PyTorch 2.4.1 and Python 3.10 / PyTorch 2.6.0 | Image, video and 3D inference, [GSO geometry](../evaluation/gso_geometry/), [HSRD appearance](../evaluation/hsrd_appearance/), [ImgEdit Judge](../evaluation/imgedit/), [MNIST feature KID](../evaluation/mnist_kid/) |
| [a100-cu117](Dockerfile_a100_cu117) | CUDA 11.7 · Python 3.10 / PyTorch 2.0.1 | [GenEval](../evaluation/geneval/), [VBench image-to-video](../evaluation/vbench_i2v/), [VBench text-to-video](../evaluation/vbench_t2v/) |

Each model's `run.sh` and each evaluation's `evaluate.py` select the image and Python environment used by the archived run. The launcher builds the image on first use. To build both from the repository root:

```bash
docker build -f dockerfiles/Dockerfile_a100_cu124 -t tianyi:a100-cu124 dockerfiles/
docker build -f dockerfiles/Dockerfile_a100_cu117 -t tianyi:a100-cu117 dockerfiles/
```

[Model entry points](../README.md) · [A100 runtime inventory](../docs/a100/runtime-profiles.csv)
