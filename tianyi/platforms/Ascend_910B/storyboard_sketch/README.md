# Storyboard Sketch on Ascend 910B

Use the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) and [LoRA](https://huggingface.co/blink7630/storyboard-sketch) with the [A100 settings](../../../models/storyboard_sketch/config.json).

```bash
bash tianyi/platforms/Ascend_910B/storyboard_sketch/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/storyboard_sketch/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model storyboard_sketch
```
