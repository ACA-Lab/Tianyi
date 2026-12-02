# Animagine XL

Generate a prompt on one A100.

```sh
bash tianyi/models/animagine_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/animagine_xl/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/Linaqruf/animagine-xl/tree/991b729cc4ff8f9678bb60277587814eed9c9e4f) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model animagine_xl
```

The archived detector recorded 66/80 for single objects and 6/20 for two objects. The mean category accuracy is **0.5625**. [GenEval protocol](../../../evaluation/geneval/README.md)
