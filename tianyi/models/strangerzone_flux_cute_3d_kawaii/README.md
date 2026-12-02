# FLUX Cute 3D Kawaii LoRA

Apply the Cute 3D Kawaii LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/strangerzonehf/Flux-Cute-3D-Kawaii-LoRA/tree/a07768e1de75fc2ef819b7230372bb32665087d9) · [Sampling settings](config.json)

```sh
bash tianyi/models/strangerzone_flux_cute_3d_kawaii/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/strangerzone_flux_cute_3d_kawaii/bench.png
```

GenEval accepted 79/80 single-object images and 16/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.89375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_cute_3d_kawaii
```
