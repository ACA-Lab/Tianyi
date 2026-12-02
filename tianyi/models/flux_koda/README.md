# FLUX Koda

Generate a single image on an A100.

```sh
bash tianyi/models/flux_koda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_koda/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/alvdansen/flux-koda/tree/9812c8d2cf02d836dd851857d7423596fe6558e5) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model flux_koda
```

The archived results give 78/80 correct single-object prompts and 13/20 correct two-object prompts. The mean of the two category accuracies is **0.8125**. [GenEval protocol](../../../evaluation/geneval/README.md)
