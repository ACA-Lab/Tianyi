# lllyasviel FLUX.1-dev Q4_K_S on MLU590

[lllyasviel’s Q4_K_S checkpoint](https://huggingface.co/lllyasviel/FLUX.1-dev-gguf/tree/76defce5950b07bbd3206a7d2a5e5b66c19ba03c) mirrors the City96 GGUF weights for FLUX.1-dev. This ComfyUI workflow generates images from text with zeroed negative conditioning. The launcher downloads the [transformer and text encoders](../../../models/lllyasviel_flux_dev_q4_k_s/config.json) from Hugging Face and the [VAE](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev) from ModelScope.

## Inference

The [workflow](../../../models/lllyasviel_flux_dev_q4_k_s/workflow.json) runs 28 Euler steps at 1024 × 1024 with the simple schedule, CFG 1 and FLUX guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/lllyasviel_flux_dev_q4_k_s/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/lllyasviel_flux_dev_q4_k_s/bench.png
```

## [GenEval](../../../../evaluation/geneval/README.md)

The first 100 prompts use seeds 42–141. The MLU590 detector accepted 79 of 80 single-object images and 18 of 20 two-object images. The mean of the two accuracies was **0.94375** on both platforms.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model lllyasviel_flux_dev_q4_k_s
```
