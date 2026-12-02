# Pony V7 Base

Generate a 1024 × 1024 image on one A100.

```sh
bash tianyi/models/pony_v7_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pony_v7_base/bench.png
```

The frozen run used ComfyUI v0.18.5 with the native BF16 Pony checkpoint, a separate FP16 Qwen Image text encoder and an FP16 VAE. The graph pads text to 768 tokens and samples an empty latent for 50 Euler steps with the simple schedule, CFG 3.5 and denoise 1. The weights are distributed under the Pony License. [Model and weights](https://huggingface.co/purplesmartai/pony-v7-base/tree/af688af595b3ed4d482e2997a0804250a06a9e8f) · [License](https://huggingface.co/purplesmartai/pony-v7-base/blob/af688af595b3ed4d482e2997a0804250a06a9e8f/LICENSE) · [Workflow](workflow.json)

Run the full GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model pony_v7_base
```

The archived detector marked 55/80 single-object and 12/20 two-object images correct, for a mean category accuracy of **0.64375**. [GenEval protocol](../../../evaluation/geneval/README.md)
