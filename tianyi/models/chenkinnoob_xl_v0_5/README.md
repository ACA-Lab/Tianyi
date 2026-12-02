# ChenkinNoob XL v0.5

Generate a single image on an A100.

```sh
bash tianyi/models/chenkinnoob_xl_v0_5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/chenkinnoob_xl_v0_5/bench.png
```

The archived run generated 1024 × 1024 images in FP16 with 28 steps, guidance scale 5.5, a CUDA generator and the EulerDiscreteScheduler scheduler. The checkpoint loader uses the SDXL base configuration and text encoders. The negative prompt is fixed in the configuration. [Published model](https://huggingface.co/ChenkinLab/ChenkinNoob-XL-V0.5/tree/2912f4675d7a07eace98725dd93e382330c30a72) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model chenkinnoob_xl_v0_5
```

The archived results give 53/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.45625**. [GenEval protocol](../../../evaluation/geneval/README.md)
