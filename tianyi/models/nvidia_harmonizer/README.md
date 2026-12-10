# NVIDIA Harmonizer

The non-temporal TorchScript model enhances one RGB image on an A100. It runs in BF16 at 1024 × 576 and resizes the result to the original image size. The checkpoint is downloaded from Hugging Face. [Model and NVIDIA Open Model License](https://huggingface.co/nvidia/Harmonizer/tree/20ca33d4612b1e98e0526b3a7ee604af5b289f58)

Example input · [input.jpg](input.jpg)

```sh
bash tianyi/models/nvidia_harmonizer/run.sh --image /workspace/tianyi/models/nvidia_harmonizer/input.jpg --output /outputs/harmonized.png
python3 evaluation/imgedit/evaluate.py --model nvidia_harmonizer
```

The archived ImgEdit run scored **0.464** (2.32/5) across 50 images. The model takes an image as its only input. The benchmark instructions are passed to ImgEdit Judge for scoring. [Evaluation](../../../evaluation/imgedit/README.md)
