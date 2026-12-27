# Spider-Verse Diffusion on Ascend 910B

The runner downloads [Spider-Verse Diffusion](https://huggingface.co/nitrosocke/spider-verse-diffusion) and uses the [A100 sampling settings](../../../models/spider_verse_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/spider_verse_diffusion/run.sh --prompt 'spiderverse style, a skateboarder above the rooftops' --seed 42 --output /outputs/spider_verse_diffusion.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model spider_verse_diffusion
```
