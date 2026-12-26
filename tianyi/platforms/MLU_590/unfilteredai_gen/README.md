# UnfilteredAI Gen on MLU590

[UnfilteredAI Gen](https://huggingface.co/UnfilteredAI/NSFW-gen/tree/0fa8176a9e6a313a17c7f76ebf6a41b85a95fd55) is an SDXL checkpoint for text-to-image generation. Weights come from Hugging Face on first use.

## Inference

Run from the repository root. The published model index is incomplete, so the launcher loads each component separately. The U-Net and text encoders run in FP16 and the VAE decodes in FP32.

```bash
bash tianyi/platforms/MLU_590/unfilteredai_gen/run.sh \
    --prompt 'a sunflower in a blue vase' --seed 42 --output /outputs/unfilteredai_gen/sample.png
```

## GenEval

The [settings](../../../models/unfilteredai_gen/config.json) match the A100 benchmark at 512 × 512 with 50 Euler ancestral steps, guidance 7.5 and seeds 42–141.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.80000** on MLU590 and **0.80625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model unfilteredai_gen
```
