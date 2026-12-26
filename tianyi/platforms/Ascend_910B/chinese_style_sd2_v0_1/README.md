# Midu Chinese Style Stable Diffusion 2 v0.1 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Midu/chinese-style-stable-diffusion-2-v0.1) and [A100 settings](../../../models/chinese_style_sd2_v0_1/config.json).

```bash
bash tianyi/platforms/Ascend_910B/chinese_style_sd2_v0_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/chinese_style_sd2_v0_1/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model chinese_style_sd2_v0_1
```
