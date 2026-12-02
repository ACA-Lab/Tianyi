# RealVisXL v2.0

Generate a single image on an A100.

```sh
bash tianyi/models/realvis_xl_v2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realvis_xl_v2_0/bench.png
```

The archived run generated 1024 × 1024 images in FP32 with 25 steps, guidance scale 7, a CUDA generator and the EulerAncestralDiscreteScheduler scheduler. The checkpoint loader uses the SDXL base configuration and text encoders. [Published model](https://huggingface.co/SG161222/RealVisXL_V2.0/tree/d9133c71c0e66c9bccc315d4c5183f97fc6e1778) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model realvis_xl_v2_0
```

The archived results give 79/80 correct single-object prompts and 15/20 correct two-object prompts. The mean of the two category accuracies is **0.86875**. [GenEval protocol](../../../evaluation/geneval/README.md)
