# DreamShaper XL Lightning on Ascend 910B

Generate a 512 × 512 image with [DreamShaper XL Lightning](https://huggingface.co/Lykon/dreamshaper-xl-lightning).

```bash
bash tianyi/platforms/Ascend_910B/dreamshaper_xl_lightning/run.sh --prompt 'A red fox on a snowy hillside' --seed 42 --output /outputs/dreamshaper_xl_lightning.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dreamshaper_xl_lightning
```
