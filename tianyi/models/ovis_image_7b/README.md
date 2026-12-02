# Ovis-Image-7B

Generate a single image on an A100.

```sh
bash tianyi/models/ovis_image_7b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ovis_image_7b/bench.png
```

The archived run loaded the model in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 4, the FlowMatchEulerDiscreteScheduler scheduler and a CPU random generator. [Published model](https://huggingface.co/ATH-MaaS/Ovis-Image-7B/tree/41be1c5821a92c970d63d7eb595a2fd3fe32b22e) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model ovis_image_7b
```

The archived results give 79/80 correct single-object prompts and 17/20 correct two-object prompts. The mean of the two category accuracies is **0.91875**. [GenEval protocol](../../../evaluation/geneval/README.md)
