# DiffBIR v1 general restoration

The v1 general checkpoint pairs a SwinIR preprocessor with a diffusion restoration model. The A100 run used the full general checkpoint, the separately released SwinIR weights, 50 DDIM steps and wavelet color correction. Input images are enlarged 4× before restoration on the 512-pixel model grid and the final output is resized back to 4× the input dimensions. [Model weights](https://huggingface.co/lxq007/DiffBIR/tree/072829acc62ad378afa55e6005c634788c83ee6c) · [Upstream inference](https://github.com/XPixelGroup/DiffBIR/tree/30355a1284496f557e8492da3bbbdd0f539a3963)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/diffbir_v1_general/run.sh --image /workspace/tianyi/models/diffbir_v1_general/portrait.jpg --output /outputs/restored.png --seed 42
python3 evaluation/commons_portraits/evaluate.py --model diffbir_v1_general
```

Run `M001215-diffbir-commons2025-sr-20261107` scored **23.697578 dB mean PSNR** and **0.569501 mean SSIM** on 96 paired photographs on one A100. Each of the 128 × 128 bicubic inputs used seed `42 + position`. [Evaluation](../../../evaluation/commons_portraits/README.md)
