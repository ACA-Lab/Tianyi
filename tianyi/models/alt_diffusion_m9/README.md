# AltDiffusion-m9

Generate a single image on an A100.

```sh
bash tianyi/models/alt_diffusion_m9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/alt_diffusion_m9/bench.png
```

The archived run used the multilingual Roberta text encoder in FP16. It retained the bundled safety checker. It generated 512 × 512 images in 25 steps with guidance scale 7.5, the PNDMScheduler scheduler and a CUDA random generator. [Published model](https://huggingface.co/BAAI/AltDiffusion-m9/tree/a5ea9e304bcf00e9d6ca28fbf81032ac31ebf624) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model alt_diffusion_m9
```

The archived results give 64/80 correct single-object prompts and 2/20 correct two-object prompts. The mean of the two category accuracies is **0.45**. [GenEval protocol](../../../evaluation/geneval/README.md)
