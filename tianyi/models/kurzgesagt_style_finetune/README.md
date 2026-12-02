# Kurzgesagt Style Finetune

Generate a single image on an A100.

```sh
bash tianyi/models/kurzgesagt_style_finetune/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kurzgesagt_style_finetune/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/questcoast/SD-Kurzgesagt-style-finetune/tree/e9894369a511e3c1713ab9f5661058702e421278) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model kurzgesagt_style_finetune
```

The archived results give 77/80 correct single-object prompts and 6/20 correct two-object prompts. The mean of the two category accuracies is **0.63125**. [GenEval protocol](../../../evaluation/geneval/README.md)
