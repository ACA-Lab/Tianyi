# LongCat-Image on Ascend 910B

The runner downloads [LongCat-Image](https://huggingface.co/meituan-longcat/LongCat-Image) and rewrites each prompt before sampling. The rewrite can vary even with a fixed image seed.

```bash
bash tianyi/platforms/Ascend_910B/longcat_image/run.sh --prompt 'a wooden bench under a cherry tree' --seed 42 --output /outputs/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model longcat_image
```
