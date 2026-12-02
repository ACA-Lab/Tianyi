# CyberRealistic Pony

Generate a single image on an A100.

```sh
bash tianyi/models/cyberrealistic_pony/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cyberrealistic_pony/bench.png
```

The archived run generated 1024 × 1024 images in FP32 with 25 steps, guidance scale 7, a CUDA generator and the EulerAncestralDiscreteScheduler scheduler. The checkpoint loader uses the SDXL base configuration and text encoders. [Published model](https://huggingface.co/cyberdelia/CyberRealisticPony/tree/bf85880a58614199d0391c93151211be2832bb8c) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model cyberrealistic_pony
```

The archived results give 74/80 correct single-object prompts and 12/20 correct two-object prompts. The mean of the two category accuracies is **0.7625**. [GenEval protocol](../../../evaluation/geneval/README.md)
