# Krea 2 Turbo Q4_K_M on MetaX C500

[Krea 2 Turbo](https://huggingface.co/vantagewithai/Krea-2-Turbo-GGUF)
generates a 1280 × 720 image from text. The Q4_K_M denoiser works with
a [Qwen3-VL encoder](https://huggingface.co/Comfy-Org/Krea-2) and the
[Qwen Image VAE](https://huggingface.co/Comfy-Org/Qwen-Image).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/krea2_turbo_q4_k_m/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [A100 workflow](../../../models/krea2_turbo_q4_k_m/workflow.json)
uses eight ER SDE steps, the simple schedule and CFG 1.
The sampler uses BF16 and zero negative conditioning.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141 for
the first 100 prompts. The overall score averages the single-object and
two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea2_turbo_q4_k_m
```
