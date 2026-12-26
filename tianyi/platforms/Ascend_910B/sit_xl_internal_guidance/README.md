# SiT-XL/2 Internal Guidance on Ascend 910B

[SiT-XL/2](https://huggingface.co/CVLUESTC/Internal-Guidance) runs on the NPU with the [EMA VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema). The CPU handles the 250 FP64 Euler–Maruyama updates.

```bash
bash tianyi/platforms/Ascend_910B/sit_xl_internal_guidance/run.sh --class-labels 207 --seed 42 --output-dir /outputs/sit_xl_internal_guidance
```

Score 100 classes against the [ImageNet validation set](../../../../evaluation/imagenet_class_fid/).

```bash
python3 -m evaluation.imagenet_class_fid.evaluate_ascend910b --model sit_xl_internal_guidance
```
