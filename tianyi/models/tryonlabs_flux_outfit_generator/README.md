# TryOnLabs FLUX Outfit Generator

Generate an image with the Outfit Generator LoRA on FLUX.1-dev. One A100 holds the FP16 pipeline. The recorded generation used 1024 × 1024 pixels, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/tryonlabs/FLUX.1-dev-LoRA-Outfit-Generator/tree/4572477605219b48c4251b8c9fa0c09b042d69dc) · [Sampling parameters](config.json)

```sh
bash tianyi/models/tryonlabs_flux_outfit_generator/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/tryonlabs_flux_outfit_generator/bench.png
```

The archived GenEval run used 100 prompts. The detector accepted 76/80 single-object and 20/20 two-object images, yielding mean category accuracy **0.975**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model tryonlabs_flux_outfit_generator
```
