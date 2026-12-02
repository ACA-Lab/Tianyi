# Pola Photo FLUX

Generate a single image on an A100.

```sh
bash tianyi/models/pola_photo_flux/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pola_photo_flux/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/alvdansen/pola-photo-flux/tree/9360b1a58aa450d9609c06cda7e7e1510a77b506) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model pola_photo_flux
```

The archived results give 79/80 correct single-object prompts and 16/20 correct two-object prompts. The mean of the two category accuracies is **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)
