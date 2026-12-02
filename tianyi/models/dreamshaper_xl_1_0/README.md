# DreamShaper XL 1.0

Generate a prompt on one A100.

```sh
bash tianyi/models/dreamshaper_xl_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamshaper_xl_1_0/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used DEISMultistepScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/Lykon/dreamshaper-xl-1-0/tree/41e6644752a8c9aa63930e6043c4fd83c7708420) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model dreamshaper_xl_1_0
```

The archived detector recorded 59/80 for single objects and 7/20 for two objects. The mean category accuracy is **0.54375**. [GenEval protocol](../../../evaluation/geneval/README.md)
