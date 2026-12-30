# BandW Manga on Ascend 910B

Use the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) and [LoRA](https://huggingface.co/alvdansen/BandW-Manga) with the [A100 settings](../../../models/bandw_manga/config.json).

```bash
bash tianyi/platforms/Ascend_910B/bandw_manga/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bandw_manga/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model bandw_manga
```
