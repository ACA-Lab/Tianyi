# City96 FLUX.1-dev Q4_K_S on MLU590

Generate images from text on one MLU590. ComfyUI loads the FLUX.1-dev transformer from [City96’s Q4_K_S checkpoint](https://huggingface.co/city96/FLUX.1-dev-gguf/tree/3c60ac659f4b1f2ab3ca8bd4488272069b36a148) in GGUF format. The launcher downloads the [transformer and text encoders](../../../models/city96_flux_dev_q4_k_s/config.json) from Hugging Face and the [VAE](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev) from ModelScope.

## Inference

The [workflow](../../../models/city96_flux_dev_q4_k_s/workflow.json) uses a fixed negative prompt and generates a 1024 × 1024 image with 28 Euler steps, the simple schedule, CFG 1 and FLUX guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/city96_flux_dev_q4_k_s/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/city96_flux_dev_q4_k_s/bench.png
```

## [GenEval](../../../../evaluation/geneval/README.md)

The first 100 prompts use seeds 42–141. The MLU590 detector accepted 79 of 80 single-object images and 18 of 20 two-object images. The mean of the two accuracies was **0.94375** on both platforms.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model city96_flux_dev_q4_k_s
```
