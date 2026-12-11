# WAI Illustrious v8.0 on MLU590

[WAI Illustrious v8.0](https://huggingface.co/John6666/wai-nsfw-illustrious-v80-sdxl/tree/925cea128f774baa7fb31cbec79f043be15b18b4) is an SDXL model for anime-style illustration. The launcher downloads the pinned Diffusers components from Hugging Face. Both platforms use 512 × 512 images, 50 Euler Ancestral steps, guidance 7.5 and a CPU generator. The MLU entry keeps the archived CLIP and UNet precision adjustments.

## Inference

```sh
bash tianyi/platforms/MLU_590/wai_illustrious_v80/run.sh --prompt 'an illustration of a forest cottage' --seed 42 --output /outputs/cottage.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model wai_illustrious_v80
```

The archived 100-prompt GenEval scores were 0.58750 on MLU590 and 0.60625 on A100.
