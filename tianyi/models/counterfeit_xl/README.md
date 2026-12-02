# CounterfeitXL

Generate a prompt on one A100.

```sh
bash tianyi/models/counterfeit_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/counterfeit_xl/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/gsdf/CounterfeitXL/tree/4708675873bd09833aabc3fd4cb2de5fcd1726ac) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model counterfeit_xl
```

The archived detector recorded 77/80 for single objects and 13/20 for two objects. The mean category accuracy is **0.80625**. [GenEval protocol](../../../evaluation/geneval/README.md)
