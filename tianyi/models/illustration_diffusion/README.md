# Illustration Diffusion

Generate one image on an A100.

```sh
bash tianyi/models/illustration_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/illustration_diffusion/bench.png
```

The archived run loaded `hollie-mengert.ckpt` with the SD 1.5 YAML and a separate CLIP text encoder and tokenizer. The bundled VAE, text encoder and UNet ran in FP16. It generated 512 × 512 images using 20 PNDM steps, guidance 7.5 and a seeded CUDA generator. [Model checkpoint](https://huggingface.co/ogkalu/Illustration-Diffusion/tree/d422f88702aafe2a62b3943aad1e094972c7a7fa) · [Inference settings](config.json)

Generate and score all 100 GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model illustration_diffusion
```

The archived run scored 78/80 for single objects and 7/20 for two objects. The mean category accuracy is **0.6625**. [GenEval protocol](../../../evaluation/geneval/README.md)
