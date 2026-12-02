# Juggernaut XI v11

Generate a prompt on one A100.

```sh
bash tianyi/models/juggernaut_xi_v11/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/juggernaut_xi_v11/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/RunDiffusion/Juggernaut-XI-v11/tree/f836518c7a75f47a9e26bc661ff9509ef2ceb7c0) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model juggernaut_xi_v11
```

The archived detector recorded 80/80 for single objects and 14/20 for two objects. The mean category accuracy is **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)
