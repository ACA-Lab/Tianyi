# Fluently XL v4

Generate a prompt on one A100.

```sh
bash tianyi/models/fluently_xl_v4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fluently_xl_v4/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerAncestralDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/fluently/Fluently-XL-v4/tree/aa3c0e2b0eee17d7f2dcfeac0098e63d7cc79403) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model fluently_xl_v4
```

The archived detector recorded 80/80 for single objects and 13/20 for two objects. The mean category accuracy is **0.825**. [GenEval protocol](../../../evaluation/geneval/README.md)
