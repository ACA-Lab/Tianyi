# Mann-E Dreams

Generate a prompt on one A100.

```sh
bash tianyi/models/mann_e_dreams/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mann_e_dreams/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/mann-e/Mann-E_Dreams/tree/aeab11b103b9211559139b4039011f634722a758) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model mann_e_dreams
```

The archived detector recorded 78/80 for single objects and 11/20 for two objects. The mean category accuracy is **0.7625**. [GenEval protocol](../../../evaluation/geneval/README.md)
