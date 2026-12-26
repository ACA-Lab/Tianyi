# Waifu Diffusion XL Aesthetic 0.9 on Ascend 910B

The [Waifu Diffusion XL UNet](https://huggingface.co/Birchlabs/waifu-diffusion-xl-unofficial) runs with the [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/waifu_diffusion_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/waifu_diffusion_xl/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model waifu_diffusion_xl
```
