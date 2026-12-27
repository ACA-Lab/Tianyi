# DreamShaper XL Turbo on Ascend 910B

Generate a 512 × 512 image with [DreamShaper XL Turbo](https://huggingface.co/Lykon/dreamshaper-xl-turbo).

```bash
bash tianyi/platforms/Ascend_910B/dreamshaper_xl_turbo/run.sh --prompt 'A greenhouse full of orchids at sunset' --seed 42 --output /outputs/dreamshaper_xl_turbo.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dreamshaper_xl_turbo
```
