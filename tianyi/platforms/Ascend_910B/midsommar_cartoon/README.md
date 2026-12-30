# Midsommar Cartoon on Ascend 910B

Use the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) and [LoRA](https://huggingface.co/alvdansen/midsommarcartoon) with the [A100 settings](../../../models/midsommar_cartoon/config.json).

```bash
bash tianyi/platforms/Ascend_910B/midsommar_cartoon/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/midsommar_cartoon/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model midsommar_cartoon
```
