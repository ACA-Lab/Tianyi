# Openjourney LoRA on MLU590

Openjourney LoRA gives Stable Diffusion 1.5 the digital illustration style of the Openjourney fine-tune. The shared MLU590 image downloads the adapter and the original Stable Diffusion Diffusers components on first use. The runner loads the base in FP16 and applies the LoRA at full strength. [Adapter](https://huggingface.co/prompthero/openjourney-lora/tree/c10e3273eaad90e8713d4d11d434386efa484425) · [Base weights](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

## Inference

Run from the repository root. The default output mount writes the image to `outputs/openjourney_lora/sample.png`. The runner uses 50 PNDM steps at 512 × 512 with guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/openjourney_lora/run.sh \
  --prompt 'an illustrated lighthouse on a rocky coast under a violet sky' \
  --seed 42 --output /outputs/openjourney_lora/sample.png
```

## Evaluation

GenEval runs 100 prompts with CPU-seeded noise. The archived MLU590 score was **0.65000**, with 76/80 single-object and 7/20 two-object prompts correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openjourney_lora
```

Images and `geneval_metrics.json` are saved under `outputs/openjourney_lora/geneval100-mlu590/`.
