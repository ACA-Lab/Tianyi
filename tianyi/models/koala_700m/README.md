# KOALA 700M

Generate a prompt on one A100.

```sh
bash tianyi/models/koala_700m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/koala_700m/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/etri-vilab/koala-700m/tree/5e73a318a1ee1b97cc31fd50f09ac13e018c0b63) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model koala_700m
```

The archived detector recorded 52/80 for single objects and 0/20 for two objects. The mean category accuracy is **0.325**. [GenEval protocol](../../../evaluation/geneval/README.md)
