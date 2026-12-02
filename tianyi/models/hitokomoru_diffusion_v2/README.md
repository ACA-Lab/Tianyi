# Hitokomoru Diffusion v2

Generate a single image on an A100.

```sh
bash tianyi/models/hitokomoru_diffusion_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hitokomoru_diffusion_v2/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 12, DPMSolverMultistepScheduler and a CUDA random generator for 512 × 728 images. [Published model](https://huggingface.co/Linaqruf/hitokomoru-diffusion-v2/tree/409f85492965294c11add87d630ce37d53a24e69) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model hitokomoru_diffusion_v2
```

The archived results give 40/80 correct single-object prompts and 3/20 correct two-object prompts. The mean of the two category accuracies is **0.325**. [GenEval protocol](../../../evaluation/geneval/README.md)
