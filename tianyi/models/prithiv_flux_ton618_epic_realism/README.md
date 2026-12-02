# FLUX Ton618 Epic Realism LoRA

Apply the Ton618 Epic Realism LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 1024 × 1024 pixels, 28 steps and a 512-token T5 limit. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/prithivMLmods/Ton618-Epic-Realism-Flux-LoRA/tree/1c5cf898d8d1b1b76c58e80fa38f5947e79838a3) · [Sampling settings](config.json)

```sh
bash tianyi/models/prithiv_flux_ton618_epic_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/prithiv_flux_ton618_epic_realism/bench.png
```

GenEval accepted 80/80 single-object images and 15/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model prithiv_flux_ton618_epic_realism
```
