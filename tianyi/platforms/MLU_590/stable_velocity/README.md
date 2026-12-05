# Stable Velocity (M001158)

SiT and the VAE run in FP32 on MLU. The original Euler–Maruyama sampler keeps its FP64 state and noise draws on CPU.

```bash
bash tianyi/platforms/MLU_590/stable_velocity/run.sh --start 6 --count 1 --output-dir /outputs/generated
python3 evaluation/stable_velocity_imagenetv2/evaluate_MLU590.py --model stable_velocity
```

The archived ImageNetV2 matched-frequency run generated 10 images per class. It scored **11.789721 FID** and **0.004272 KID**.
