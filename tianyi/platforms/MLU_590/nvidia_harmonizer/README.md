# NVIDIA Harmonizer on MLU590

Harmonizer adjusts an image's appearance while preserving its content. The
non-temporal checkpoint processes one image at a time. It resizes the input
to 1024 × 576, runs the frozen model in BF16, and restores the original image
size with bilinear interpolation. The MLU adapter evaluates the checkpoint's
RMSNorm in FP32 and casts its output once to BF16.
[Author checkpoint](https://huggingface.co/nvidia/Harmonizer/tree/20ca33d4612b1e98e0526b3a7ee604af5b289f58)

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the pinned checkpoint from Hugging Face.

Example input · [input.jpg](../../../models/nvidia_harmonizer/input.jpg)

```bash
tianyi/platforms/MLU_590/nvidia_harmonizer/run.sh \
  --image /workspace/tianyi/models/nvidia_harmonizer/input.jpg \
  --output /outputs/harmonized.png
```

ImgEdit downloads the 50 test images. The editing instruction is used by the
Judge. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model nvidia_harmonizer
```
