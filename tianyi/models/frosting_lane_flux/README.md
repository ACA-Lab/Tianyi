# Frosting Lane FLUX

Generate a single image on an A100.

```sh
bash tianyi/models/frosting_lane_flux/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/frosting_lane_flux/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/alvdansen/frosting_lane_flux/tree/46f22b984e7f492304006d9e75fbf570a2e29320) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model frosting_lane_flux
```

The archived results give 74/80 correct single-object prompts and 15/20 correct two-object prompts. The mean of the two category accuracies is **0.8375**. [GenEval protocol](../../../evaluation/geneval/README.md)
