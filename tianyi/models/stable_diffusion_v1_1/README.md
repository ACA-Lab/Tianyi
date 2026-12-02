# Stable Diffusion v1.1

Generate a single image on an A100.

```sh
bash tianyi/models/stable_diffusion_v1_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_v1_1/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the PNDM scheduler, 25 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/CompVis/stable-diffusion-v1-1/tree/574555a657f0c8d6e970a02c7e095e9d4220dcbf) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model stable_diffusion_v1_1
```

The archived results give 78/80 correct single-object prompts and 6/20 correct two-object prompts. The mean of the two category accuracies is **0.6375**. [GenEval protocol](../../../evaluation/geneval/README.md)
