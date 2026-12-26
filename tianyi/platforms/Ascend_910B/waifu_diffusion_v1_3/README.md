# Waifu Diffusion v1.3 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/hakurei/waifu-diffusion-v1-3) and [A100 settings](../../../models/waifu_diffusion_v1_3/config.json).

```bash
bash tianyi/platforms/Ascend_910B/waifu_diffusion_v1_3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/waifu_diffusion_v1_3/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model waifu_diffusion_v1_3
```
