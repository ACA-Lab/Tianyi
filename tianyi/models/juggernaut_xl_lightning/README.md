# Juggernaut XL Lightning

Generate a prompt on one A100.

```sh
bash tianyi/models/juggernaut_xl_lightning/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/juggernaut_xl_lightning/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/RunDiffusion/Juggernaut-XL-Lightning/tree/9c35e7ca1112b7e567ae7b24400b83935909916d) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model juggernaut_xl_lightning
```

The archived detector recorded 77/80 for single objects and 13/20 for two objects. The mean category accuracy is **0.80625**. [GenEval protocol](../../../evaluation/geneval/README.md)
