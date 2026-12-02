# Picasso Diffusion 1.1

Generate a single image on an A100.

```sh
bash tianyi/models/picasso_diffusion_1_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/picasso_diffusion_1_1/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the PNDM scheduler, 20 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. The negative prompt in the configuration is applied to every input. [Published model](https://huggingface.co/aipicasso/picasso-diffusion-1-1/tree/ed4e0139cf4ebac9314d423126320cae6d70bd71) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model picasso_diffusion_1_1
```

The archived results give 34/80 correct single-object prompts and 1/20 correct two-object prompts. The mean of the two category accuracies is **0.2375**. [GenEval protocol](../../../evaluation/geneval/README.md)
