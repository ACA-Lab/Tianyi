# FLUX Isometric 3D LoRA

Apply the Isometric 3D LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 1024 × 1024 pixels, 28 steps and a 512-token T5 limit. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/strangerzonehf/Flux-Isometric-3D-LoRA/tree/9a85c3b101e9bd89ea6b64d5dbbaf410bc3afa2b) · [Sampling settings](config.json)

```sh
bash tianyi/models/strangerzone_flux_isometric_3d/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/strangerzone_flux_isometric_3d/bench.png
```

GenEval accepted 78/80 single-object images and 17/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.9125**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_isometric_3d
```
