# NVIDIA Harmonizer on MetaX C500

Harmonizer enhances a single RGB photo. It downloads the same [non-temporal TorchScript checkpoint](https://huggingface.co/nvidia/Harmonizer/tree/20ca33d4612b1e98e0526b3a7ee604af5b289f58) as the A100 model, runs in BF16 at 1024 × 576 and restores the original image size. The C500 implementation provides the RMSNorm operator and runs the first convolution on the CPU.

## Inference

[Build the shared image](../README.md#setup) from the repository root. Set `MUXI_RENDER_DEVICE` to your card's render node.

Example input · [input.jpg](../../../models/nvidia_harmonizer/input.jpg)

```sh
bash tianyi/platforms/MUXI_C500/nvidia_harmonizer/run.sh \
  --image /workspace/tianyi/models/nvidia_harmonizer/input.jpg \
  --output /outputs/harmonized.png
```

The result is saved as `outputs/harmonized.png`.

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nvidia_harmonizer
```

Only the [ImgEdit Judge](../../../../evaluation/imgedit/README.md) receives the editing instructions. Harmonizer scored **0.446** across the 50 images on C500 and **0.464** on A100.
