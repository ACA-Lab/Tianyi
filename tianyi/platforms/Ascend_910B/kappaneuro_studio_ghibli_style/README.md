# KappaNeuro Studio Ghibli Style on Ascend 910B

Use the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) and [LoRA](https://huggingface.co/KappaNeuro/studio-ghibli-style) with the [A100 settings](../../../models/kappaneuro_studio_ghibli_style/config.json).

```bash
bash tianyi/platforms/Ascend_910B/kappaneuro_studio_ghibli_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kappaneuro_studio_ghibli_style/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model kappaneuro_studio_ghibli_style
```
