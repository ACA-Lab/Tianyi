# DreamShaper XL v2 Turbo on Ascend 910B

Generate a 512 × 512 image with [DreamShaper XL v2 Turbo](https://huggingface.co/Lykon/dreamshaper-xl-v2-turbo).

```bash
bash tianyi/platforms/Ascend_910B/dreamshaper_xl_v2_turbo/run.sh --prompt 'A lighthouse on a rocky island at dusk' --seed 42 --output /outputs/dreamshaper_xl_v2_turbo.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dreamshaper_xl_v2_turbo
```
