# Luma IMM on Ascend 910B

Generate a 256 × 256 image in eight steps with CFG 1.5. The runner downloads [IMM](https://huggingface.co/lumaai/imm) and the [VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema) from Hugging Face.

```sh
bash tianyi/platforms/Ascend_910B/luma_imm/run.sh --class-id 6 --seed 42 --output /outputs/imm.png
bash tianyi/platforms/Ascend_910B/luma_imm/run.sh --evaluate --output-dir /outputs/imm
```

The [ImageNetV2 evaluation](../../../../evaluation/imm_imagenetv2/) uses one image per class for 100 classes. The DiT and VAE run on the NPU. The CPU handles FP64 sampling and computes KID and FID.
