# Waifu Diffusion 1.5 Beta 3 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/waifu-diffusion/wd-1-5-beta3) and [A100 settings](../../../models/wd_1_5_beta3/config.json).

```bash
bash tianyi/platforms/Ascend_910B/wd_1_5_beta3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wd_1_5_beta3/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model wd_1_5_beta3
```
