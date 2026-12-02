# Superhero Diffusion

Generate one image on an A100.

```sh
bash tianyi/models/superhero_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/superhero_diffusion/bench.png
```

The archived run loaded `superhero-diffusion.ckpt` with the SD 1.5 YAML and a separate CLIP text encoder and tokenizer. The bundled VAE, text encoder and UNet ran in FP16. It generated 512 × 512 images using 20 PNDM steps, guidance 7.5 and a seeded CUDA generator. [Model checkpoint](https://huggingface.co/ogkalu/Superhero-Diffusion/tree/0227306152965e9af9f855cae95bdfb30dc1cbe8) · [Inference settings](config.json)

Generate and score all 100 GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model superhero_diffusion
```

The archived run scored 79/80 for single objects and 4/20 for two objects. The mean category accuracy is **0.59375**. [GenEval protocol](../../../evaluation/geneval/README.md)
