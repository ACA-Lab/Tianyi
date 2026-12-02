# ChenkinNoob XL v0.1

Generate a prompt on one A100.

```sh
bash tianyi/models/chenkinnoob_xl_v0_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/chenkinnoob_xl_v0_1/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/ChenkinLab/ChenkinNoob-XL-V0.1/tree/865a3563e23e42eff1fbb766d553ef9f4fb631a0) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model chenkinnoob_xl_v0_1
```

The archived detector recorded 26/80 for single objects and 0/20 for two objects. The mean category accuracy is **0.1625**. [GenEval protocol](../../../evaluation/geneval/README.md)
