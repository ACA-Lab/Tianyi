# Cool Japan Diffusion for Learning 2.0

Generate a 512 × 512 image on one A100 with AI Picasso's text-to-image model. The runner loads the Diffusers UNet, CLIP text encoder and VAE from the pinned release. The benchmark used FP16, 50 DDIM steps, guidance scale 7.5 and a seeded CPU noise generator. [Model release](https://huggingface.co/aipicasso/cool-japan-diffusion-for-learning-2-0/tree/5435f9990f8c9cbcd8bc251d58a7677897abf69d) · [Generation settings](config.json)

```bash
bash tianyi/models/cool_japan_diffusion_for_learning_2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cool_japan_diffusion_for_learning_2_0/bench.png
```

Run the full 100-image evaluation from the repository root. The archived GenEval score was **0.6625**, with 78 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model cool_japan_diffusion_for_learning_2_0
```
