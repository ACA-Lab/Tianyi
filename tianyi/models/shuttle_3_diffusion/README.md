# Shuttle 3 Diffusion

The denoiser and FP32 VAE ran on GPU 0. Both FP16 text encoders ran on GPU 1. The archived run enabled VAE tiling and slicing. It generated 1024 × 1024 images at 28 steps and guidance 3.5 with a CPU generator and a 512-token T5 limit. [Model](https://huggingface.co/shuttleai/shuttle-3-diffusion/tree/7b614c4766aa486b7a1af9234cfce94255b1623b) · [Configuration](config.json)

```sh
bash tianyi/models/shuttle_3_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shuttle_3_diffusion/bench.png
```

GenEval accepted 77/80 single-object images and 17/20 two-object images across 100 prompts. Mean category accuracy was **0.90625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shuttle_3_diffusion
```
