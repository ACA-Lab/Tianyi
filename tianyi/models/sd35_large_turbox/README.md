# TensorArt SD3.5 Large TurboX

[TurboX](https://huggingface.co/tensorart/stable-diffusion-3.5-large-TurboX/tree/23edf37b1f32734c2a2fdb4374b35bf9c76a063c)
is an eight-step text-to-image model based on Stable Diffusion 3.5 Large.
The launcher downloads the complete checkpoint, including the TurboX weights.

## Inference

The [configuration](config.json) sets 768 × 1024 pixels and guidance 1.5.
The pipeline runs in FP16 on one A100 with VAE tiling. It moves idle
components to host memory between stages.

```sh
bash tianyi/models/sd35_large_turbox/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd35_large_turbox/bench.png
```

## Evaluation

Run all 553 [GenEval](../../../evaluation/geneval/README.md) prompts with
seeds 42–594. The score averages accuracy over six categories.

```sh
python3 evaluation/geneval/evaluate.py --model sd35_large_turbox --full
```
