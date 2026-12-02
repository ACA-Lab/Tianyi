# Softpasty FLUX Dev

Generate a single image on an A100.

```sh
bash tianyi/models/softpasty_flux_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/softpasty_flux_dev/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/alvdansen/softpasty-flux-dev/tree/aeeeb212bcf49d125d2659d0d2e16aa0e9727acd) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model softpasty_flux_dev
```

The archived results give 73/80 correct single-object prompts and 9/20 correct two-object prompts. The mean of the two category accuracies is **0.68125**. [GenEval protocol](../../../evaluation/geneval/README.md)
