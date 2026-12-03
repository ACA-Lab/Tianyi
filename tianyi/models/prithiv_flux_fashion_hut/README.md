# FLUX Fashion Hut Modeling LoRA

Apply the Fashion Hut Modeling LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 1024 × 1024 pixels, 28 steps and a 512-token T5 limit. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/prithivMLmods/Fashion-Hut-Modeling-LoRA/tree/aa3c23596006efbbf298e6ba12f650eee2a46347) · [Sampling settings](config.json)

```sh
bash tianyi/models/prithiv_flux_fashion_hut/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/prithiv_flux_fashion_hut/bench.png
```

GenEval accepted 79/80 single-object images and 17/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.91875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model prithiv_flux_fashion_hut
```
