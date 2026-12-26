# Knollingcase SD 2.0 Embedding on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/waifu-diffusion/wd-1-5-beta3) and [A100 settings](../../../models/knollingcase_sd2_embedding/config.json).

```bash
bash tianyi/platforms/Ascend_910B/knollingcase_sd2_embedding/run.sh --prompt 'a model train in a display case, kc16' --seed 42 --output /outputs/knollingcase_sd2_embedding/train.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model knollingcase_sd2_embedding
```
