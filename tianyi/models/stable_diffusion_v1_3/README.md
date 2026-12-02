# Stable Diffusion v1.3

Generate a single image on an A100.

```sh
bash tianyi/models/stable_diffusion_v1_3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_v1_3/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the PNDM scheduler, 25 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/CompVis/stable-diffusion-v1-3/tree/159f26fccae6e3ea26c797ad24c5e7033da5b1ee) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model stable_diffusion_v1_3
```

The archived results give 79/80 correct single-object prompts and 4/20 correct two-object prompts. The mean of the two category accuracies is **0.59375**. [GenEval protocol](../../../evaluation/geneval/README.md)
