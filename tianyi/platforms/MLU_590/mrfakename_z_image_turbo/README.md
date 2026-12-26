# Z-Image-Turbo on MLU590

[mrfakename/Z-Image-Turbo](https://huggingface.co/mrfakename/Z-Image-Turbo) generates images from text in nine steps. The launcher downloads the [pinned Diffusers weights](../../../models/mrfakename_z_image_turbo/config.json) from Hugging Face. On MLU590, rotary embeddings use separate real and imaginary tensors.

## Inference

Generate a 1024 × 1024 image in BF16 with guidance disabled. The text encoder, transformer and VAE run on MLU590 in turn.

```bash
bash tianyi/platforms/MLU_590/mrfakename_z_image_turbo/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/mrfakename_z_image_turbo/bench.png
```

## [GenEval](../../../../evaluation/geneval/README.md)

The first 100 prompts use seeds 42–141. The MLU590 run scored **0.95000** and the A100 run scored **0.92500**. Scoring the saved images on MLU590 reproduced all 100 original decisions.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model mrfakename_z_image_turbo
```
