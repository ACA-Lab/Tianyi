# FLUX Icon Kit LoRA

Apply the Icon Kit LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 1024 × 1024 pixels, 28 steps and a 512-token T5 limit. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/strangerzonehf/Flux-Icon-Kit-LoRA/tree/79b299516171e85ffa4c860729e771287e0e7c57) · [Sampling settings](config.json)

```sh
bash tianyi/models/strangerzone_flux_icon_kit/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/strangerzone_flux_icon_kit/bench.png
```

GenEval accepted 74/80 single-object images and 14/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.8125**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_icon_kit
```
