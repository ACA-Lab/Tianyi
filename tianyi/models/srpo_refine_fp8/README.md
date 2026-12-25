# SRPO Refine FP8 on A100

[SRPO Refine FP8](https://huggingface.co/wikeeyang/SRPO-Refine-Quantized-v1.0/tree/09b3d7ace812d997019d799e05b12307601dc6e3) is a quantized FLUX.1-dev model for text-to-image generation. The workflow uses 25 Euler steps, the beta schedule, CFG 1 and FLUX guidance 3.5. Images are 768 pixels wide and 1024 pixels high.

## Inference

The launcher downloads the model, CLIP-GmP and FLAN T5-XXL from Hugging Face and the VAE from ModelScope.

```sh
bash tianyi/models/srpo_refine_fp8/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/srpo_refine_fp8/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141. The score averages accuracy on 80 single-object prompts and 20 two-object prompts.

```sh
python3 evaluation/geneval/evaluate.py --model srpo_refine_fp8
```
