# Hyper-SD 8-step CFG LoRA (SDXL)

Generate an image on one A100.

```sh
bash tianyi/models/hyper_sdxl_8step_cfg/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/hyper_sdxl_8step_cfg/bench.png
```

The evaluation activated the `Hyper-SDXL-8steps-CFG-lora.safetensors` adapter at scale 1. It used 8 steps, guidance 5 and the EulerDiscreteScheduler scheduler from the base checkpoint. It generated 768 × 768 images with FP16 weights and a CUDA generator. [Published adapter](https://huggingface.co/ByteDance/Hyper-SD/tree/bc08d970a87c74c71209491d64e3525845698863) · [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model hyper_sdxl_8step_cfg
```

The archived detector marked 64/80 single-object and 7/20 two-object images correct. The mean category accuracy is **0.575**. [GenEval protocol](../../../evaluation/geneval/README.md)
