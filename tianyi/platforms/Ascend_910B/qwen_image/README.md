# Qwen-Image

The first run downloads [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image). Images are 1664 × 928.

```bash
tianyi/platforms/Ascend_910B/qwen_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model qwen_image
```
