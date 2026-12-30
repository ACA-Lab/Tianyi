# 3D Render Style XL on Ascend 910B

Use the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) and [LoRA](https://huggingface.co/goofyai/3d_render_style_xl) with the [A100 settings](../../../models/goofyai_3d_render_style_xl/config.json).

```bash
bash tianyi/platforms/Ascend_910B/goofyai_3d_render_style_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/goofyai_3d_render_style_xl/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model goofyai_3d_render_style_xl
```
