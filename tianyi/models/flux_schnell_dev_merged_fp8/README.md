# FLUX.1 Schnell–Dev merged FP8

Generate 1024 × 1024 images on one A100 with ComfyUI 0.18.5, 28 Euler steps and the simple schedule. The single checkpoint supplies the transformer, both text encoders and the VAE. The benchmark used 28 steps and sampler CFG 1 with an empty negative prompt. [Checkpoint](https://huggingface.co/drbaph/FLUX.1-schnell-dev-merged-fp8-4step/tree/c8e85d809dfa7132b4e8ec66ec4dda41a32e3077) · [Workflow](workflow.json)

```sh
bash tianyi/models/flux_schnell_dev_merged_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_schnell_dev_merged_fp8/bench.png
```

GenEval accepted 79/80 single-object images and 17/20 two-object images across 100 prompts. Mean category accuracy was **0.91875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_schnell_dev_merged_fp8
```
