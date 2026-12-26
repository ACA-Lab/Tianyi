# Mineskin Diffusion on MLU590

[Mineskin](https://huggingface.co/WiNE-iNEFF/Mineskin-Diffusion-v1.0/tree/06514e3e9dc184773c445ce207ca1fb6193cc216) generates 64 × 64 RGBA skin textures without a prompt. It runs the author's 30-step DDIM sampler on one MLU590. NumPy approximates the initial CUDA noise for each seed.

## Inference

The first run downloads the U-Net and scheduler. This example writes four PNGs to `outputs/mineskin_diffusion/` using seeds 42–45.

```bash
bash tianyi/platforms/MLU_590/mineskin_diffusion/run.sh --seed 42 --count 4 --output-dir /outputs/mineskin_diffusion
```

## Evaluation

The [Minecraft skins evaluation](../../../../evaluation/minecraft_skins/README.md) compares 100 generated skins with rows 0–99 of the reference dataset. Both sets are composited over gray before scoring. MLU590 scored 98.12765 FID and 0.042375 KID. A100 scored 98.14844 and 0.042493.

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model mineskin_diffusion
```
