# LCM SDXL on MLU590

This image editor replaces the SDXL Base 1.0 UNet with the author's distilled
consistency UNet. Both FP16 checkpoints come from Hugging Face. As in the
A100 run, the runner resizes the complete RGB source to 1024 × 1024 with
Lanczos and uses four LCM steps, guidance 1.5 and strength 0.5.
[SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [LCM UNet](https://huggingface.co/latent-consistency/lcm-sdxl/tree/8b5d1b76b33abc5a5887c3f9ee8bffea2365dfe1)

```sh
bash tianyi/platforms/MLU_590/lcm_sdxl/run.sh \
    --image /outputs/source.jpg --prompt 'Transfer the image into a hand-sculpted claymation style.' \
    --seed 42 --output /outputs/clay.png
```

The evaluator downloads the 50 fixed ImgEdit inputs and applies the same
Judge rubric as A100.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model lcm_sdxl
```
