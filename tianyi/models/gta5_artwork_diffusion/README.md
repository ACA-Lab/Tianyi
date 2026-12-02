# GTA5 Artwork Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/gta5_artwork_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/gta5_artwork_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/ItsJayQz/GTA5_Artwork_Diffusion/tree/8b4167875f77619910ae583af3f8080ef9db8c5c) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model gta5_artwork_diffusion
```

The archived results give 77/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.60625**. [GenEval protocol](../../../evaluation/geneval/README.md)
