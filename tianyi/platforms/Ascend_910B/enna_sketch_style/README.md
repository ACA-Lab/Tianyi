# Enna Sketch Style on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/alvdansen/enna-sketch-style) and [A100 settings](../../../models/enna_sketch_style/config.json).

```bash
bash tianyi/platforms/Ascend_910B/enna_sketch_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/enna_sketch_style/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model enna_sketch_style
```
