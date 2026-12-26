# Waifu Diffusion 1.5 Beta 2 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/waifu-diffusion/wd-1-5-beta2) and [A100 settings](../../../models/wd_1_5_beta2/config.json).

```bash
bash tianyi/platforms/Ascend_910B/wd_1_5_beta2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wd_1_5_beta2/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model wd_1_5_beta2
```
