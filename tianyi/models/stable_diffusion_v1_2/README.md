# Stable Diffusion v1.2

Generate a single image on an A100.

```sh
bash tianyi/models/stable_diffusion_v1_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_v1_2/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the PNDM scheduler, 25 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/CompVis/stable-diffusion-v1-2/tree/f519eebf1372598b85ab317ec273a63ebeddd5eb) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model stable_diffusion_v1_2
```

The archived results give 78/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.6125**. [GenEval protocol](../../../evaluation/geneval/README.md)
