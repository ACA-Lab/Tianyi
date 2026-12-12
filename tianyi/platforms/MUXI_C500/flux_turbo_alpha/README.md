# FLUX Turbo Alpha on MetaX C500

[Turbo Alpha](https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha) is
a distilled LoRA for [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
The [A100 benchmark](../../../models/flux_turbo_alpha/config.json) uses
28 steps at 1024 × 1024 and guidance 3.5. Both platforms use FP16 inference,
model CPU offload and FP32 VAE decoding.

## Inference

Run from the repository root with the [shared C500 image](../whitebox_cartoonizer/README.md).
The launcher fetches the base model from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux_turbo_alpha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_turbo_alpha/bench.png
```

## Evaluation

Generate one image for each of the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md).
The CPU evaluator reports the mean accuracy across the single-object and
two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_turbo_alpha
```
