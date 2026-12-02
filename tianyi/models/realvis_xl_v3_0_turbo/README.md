# RealVisXL v3.0 Turbo

Generate a single image on an A100.

```sh
bash tianyi/models/realvis_xl_v3_0_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realvis_xl_v3_0_turbo/bench.png
```

The archived run generated 1024 × 1024 images in FP32 with 5 steps, guidance scale 2, a CUDA generator and the DPMSolverMultistepScheduler scheduler. The checkpoint loader uses the SDXL base configuration and text encoders. [Published model](https://huggingface.co/SG161222/RealVisXL_V3.0_Turbo/tree/62e0db9120186c08f6e9f1b6bf91ec2964ecbc7a) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model realvis_xl_v3_0_turbo
```

The archived results give 79/80 correct single-object prompts and 13/20 correct two-object prompts. The mean of the two category accuracies is **0.81875**. [GenEval protocol](../../../evaluation/geneval/README.md)
