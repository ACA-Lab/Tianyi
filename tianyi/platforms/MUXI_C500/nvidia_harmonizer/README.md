# NVIDIA Harmonizer on MetaX C500

Harmonizer enhances a single RGB photo. It downloads the same [non-temporal TorchScript checkpoint](https://huggingface.co/nvidia/Harmonizer/tree/20ca33d4612b1e98e0526b3a7ee604af5b289f58) as the A100 model, runs in BF16 at 1024 × 576 and restores the original image size. C500 runs the convolutions on the device and uses BF16 projections for the image tokens. The TorchScript model uses PyTorch RMSNorm in place of the Transformer Engine operator.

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

Only the [ImgEdit Judge](../../../../evaluation/imgedit/README.md) receives the editing instructions. Harmonizer processes the 50 source photos without a prompt or seed.
