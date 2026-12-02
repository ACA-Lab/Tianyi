# RealVisXL v5.0

Generate a single image on an A100.

```sh
bash tianyi/models/realvis_xl_v5_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realvis_xl_v5_0/bench.png
```

The archived run generated 1024 × 1024 images in FP16 with 25 steps, guidance scale 7, a CUDA generator and the EulerAncestralDiscreteScheduler scheduler. [Published model](https://huggingface.co/SG161222/RealVisXL_V5.0/tree/ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model realvis_xl_v5_0
```

The archived results give 79/80 correct single-object prompts and 16/20 correct two-object prompts. The mean of the two category accuracies is **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)
