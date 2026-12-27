# DreamShaper XL 1.0 on Ascend 910B

Generate a 512 × 512 image with [DreamShaper XL 1.0](https://huggingface.co/Lykon/dreamshaper-xl-1-0).

```bash
bash tianyi/platforms/Ascend_910B/dreamshaper_xl_1_0/run.sh --prompt 'A fishing boat at sunrise, soft pastel colors' --seed 42 --output /outputs/dreamshaper_xl_1_0.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dreamshaper_xl_1_0
```
