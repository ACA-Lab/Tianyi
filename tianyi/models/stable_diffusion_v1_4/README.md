# Stable Diffusion v1.4

Generate a single image on an A100.

```sh
bash tianyi/models/stable_diffusion_v1_4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_v1_4/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 20 steps, guidance scale 7.5, PNDMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/CompVis/stable-diffusion-v1-4/tree/133a221b8aa7292a167afc5127cb63fb5005638b) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model stable_diffusion_v1_4
```

The archived results give 80/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.625**. [GenEval protocol](../../../evaluation/geneval/README.md)
