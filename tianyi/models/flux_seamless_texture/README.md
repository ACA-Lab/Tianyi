# FLUX Seamless Texture LoRA

Apply the Seamless Texture LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 512 × 512 pixels, 50 steps and a 512-token T5 limit. Guidance was 7.5 with a CPU generator. [Adapter](https://huggingface.co/gokaygokay/Flux-Seamless-Texture-LoRA/tree/7ac92febda001f54e39b1434de5984c38dd36c33) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_seamless_texture/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_seamless_texture/bench.png
```

GenEval accepted 69/80 single-object images and 11/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.70625**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_seamless_texture
```
