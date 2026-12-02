# e621 Rising v3

Generate a prompt on one A100.

```sh
bash tianyi/models/e621_rising_v3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/e621_rising_v3/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/hearmeneigh/e621-rising-v3/tree/7183029e206e39868883d42ea279b8b2b23047d3) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model e621_rising_v3
```

The archived detector recorded 32/80 for single objects and 0/20 for two objects. The mean category accuracy is **0.2**. [GenEval protocol](../../../evaluation/geneval/README.md)
