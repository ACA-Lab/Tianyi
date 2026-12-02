# Haunted Linework FLUX

Generate a single image on an A100.

```sh
bash tianyi/models/haunted_linework_flux/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/haunted_linework_flux/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/alvdansen/haunted_linework_flux/tree/22811d1383dd9ce2d01e918bb741b9f97568fa94) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model haunted_linework_flux
```

The archived results give 78/80 correct single-object prompts and 8/20 correct two-object prompts. The mean of the two category accuracies is **0.6875**. [GenEval protocol](../../../evaluation/geneval/README.md)
