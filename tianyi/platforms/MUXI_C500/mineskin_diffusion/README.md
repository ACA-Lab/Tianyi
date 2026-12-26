# Mineskin Diffusion

Mineskin Diffusion generates 64 × 64 RGBA Minecraft skin textures. It uses the
published weights and the same FP32 DDIM sampler with 30 steps as the A100
entry. The C500 launcher enables MACA's A100-compatible random number generator
for the initial noise. [Model card and weights](https://huggingface.co/WiNE-iNEFF/Mineskin-Diffusion-v1.0/tree/06514e3e9dc184773c445ce207ca1fb6193cc216)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's
render node. The first run downloads the weights.

```sh
bash tianyi/platforms/MUXI_C500/mineskin_diffusion/run.sh \
  --seed 42 --count 1 --output-dir /outputs/mineskin_diffusion
```

The evaluation generates 100 skins with seeds 42–141 and compares them with
100 frozen reference textures. The accepted C500 run scored FID 98.056 and
KID 0.042387, compared with 98.148 and 0.042493 on A100.
[Dataset and evaluation](../../../../evaluation/minecraft_skins/README.md)

```sh
python3 -m evaluation.minecraft_skins.evaluate_MUXIC500
```
