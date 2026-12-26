# DiffBIR v1 general restoration on MetaX C500

DiffBIR uses SwinIR to clean up a low-resolution image before restoring
detail with a diffusion model. The C500 entry uses the [A100 inference
code](../../../models/diffbir_v1_general/infer.py) for 4× upscaling with
50 DDIM steps, control strength 1 and wavelet color correction.

[Build the shared image](../README.md#setup). The launcher downloads the [general and SwinIR weights](https://huggingface.co/lxq007/DiffBIR/tree/072829acc62ad378afa55e6005c634788c83ee6c).

Example input · [portrait.jpg](../../../models/diffbir_v1_general/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/diffbir_v1_general/run.sh \
  --image /workspace/tianyi/models/diffbir_v1_general/portrait.jpg \
  --output /outputs/restored.png --seed 42
```

The [Commons 2025 evaluation](../../../../evaluation/commons_portraits/README.md)
reduces 96 portraits to 128 × 128 and compares each restored image with its
512 × 512 reference. C500 averaged 23.501653 dB PSNR and 0.551631 SSIM.

```sh
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model diffbir_v1_general
```
