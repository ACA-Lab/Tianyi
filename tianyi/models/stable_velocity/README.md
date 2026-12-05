# Stable Velocity

Run the SiT-XL/2 checkpoint on one A100 with CUDA 12.4. The checkpoint and VAE download from Hugging Face. The SDE sampler uses 250 steps and CFG 1.8. The class is the sample position modulo 1,000, with a default seed of 42 plus that position. [Model release](https://huggingface.co/linYD0718/stable-velocity)

```bash
tianyi/models/stable_velocity/run.sh --start 6 --count 1 --output-dir outputs/stable_velocity
```

```bash
GPU_ID=0,1,2,3 python3 -m evaluation.stable_velocity_imagenetv2.evaluate
```

The evaluation generates ten images per ImageNet class and compares their distribution with all 10,000 ImageNetV2 matched-frequency references. The archived FID was 11.596789047570784 and KID was 0.0041384536536505975.
