# Balloon Art Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/balloon_art_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/balloon_art_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 25 steps, guidance scale 7, PNDMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/Fictiverse/Stable_Diffusion_BalloonArt_Model/tree/45009776680cd77424d4605b8b17b27ba2757cff) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model balloon_art_diffusion
```

The archived results give 79/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.61875**. [GenEval protocol](../../../evaluation/geneval/README.md)
