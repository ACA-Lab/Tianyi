# SDXL DPO Turbo on MLU590

[SDXL DPO Turbo](https://huggingface.co/thibaud/sdxl_dpo_turbo/tree/dc2cc23979a6bab82905ec6354fbd34aa82ad813) merges SDXL Turbo and SDXL DPO for text-to-image
generation. This preset uses the eight inference steps specified in the
[model card](https://huggingface.co/thibaud/sdxl_dpo_turbo/blob/dc2cc23979a6bab82905ec6354fbd34aa82ad813/README.md#L14-L16).
The checkpoint uses Euler sampling at 1024 × 1024 with the default guidance
scale of 5.

## Inference

Run from the repository root. The first run downloads the Diffusers
components from Hugging Face and loads the model in FP16.

```sh
bash tianyi/platforms/MLU_590/sdxl_dpo_turbo_8step/run.sh --prompt 'a red bicycle' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_dpo_turbo_8step
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141. Both devices use the same CPU generator.
