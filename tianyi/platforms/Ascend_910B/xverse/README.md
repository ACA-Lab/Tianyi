# XVerse on Ascend 910B

The runner downloads [XVerse](https://huggingface.co/ByteDance/XVerse), [CLIP](https://huggingface.co/openai/clip-vit-large-patch14) and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
The [A100 settings](../../../models/xverse/config.json) use 28 steps at 768 × 768 with subject modulation disabled.

```bash
bash tianyi/platforms/Ascend_910B/xverse/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/xverse/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model xverse
```
