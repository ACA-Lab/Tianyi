# Openjourney LoRA on MLU590

[Openjourney LoRA](https://huggingface.co/prompthero/openjourney-lora) gives Stable Diffusion 1.5 a digital illustration style. The launcher downloads the same [checkpoint, CLIP text encoder and adapter](../../../models/openjourney_lora/config.json) as the A100 runner. It applies the adapter at full strength, denoises in FP16 and decodes the image in FP32 on MLU590.

## Inference

Run from the repository root. The CPU generates the initial noise from the seed. The sampler uses 50 PNDM steps, a guidance scale of 7.5 and an empty negative prompt to produce a 512 × 512 image.

```sh
bash tianyi/platforms/MLU_590/openjourney_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openjourney_lora/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openjourney_lora
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 and scores them on the CPU. Both MLU590 and A100 scored **0.65625**, with 77 of 80 single-object prompts and 7 of 20 two-object prompts correct. The images and `geneval_metrics.json` are saved under `outputs/openjourney_lora/geneval100-mlu590/`.
