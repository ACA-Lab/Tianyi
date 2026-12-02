# Cats Musical Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/cats_musical_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cats_musical_diffusion/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the PNDM scheduler, 25 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/dallinmackay/Cats-Musical-diffusion/tree/90d20ad3c7697c8181644e057843a25ea9dcf513) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model cats_musical_diffusion
```

The archived results give 77/80 correct single-object prompts and 4/20 correct two-object prompts. The mean of the two category accuracies is **0.58125**. [GenEval protocol](../../../evaluation/geneval/README.md)
