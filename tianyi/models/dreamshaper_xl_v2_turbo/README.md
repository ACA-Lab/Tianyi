# DreamShaper XL v2 Turbo

Generate a prompt on one A100.

```sh
bash tianyi/models/dreamshaper_xl_v2_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamshaper_xl_v2_turbo/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/Lykon/dreamshaper-xl-v2-turbo/tree/f70ad5bce436c640d23fc02cd0a6ccc787280b6e) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model dreamshaper_xl_v2_turbo
```

The archived detector recorded 80/80 for single objects and 11/20 for two objects. The mean category accuracy is **0.775**. [GenEval protocol](../../../evaluation/geneval/README.md)
