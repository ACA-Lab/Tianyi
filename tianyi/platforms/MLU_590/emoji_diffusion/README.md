# Emoji Diffusion on MLU590

[Emoji Diffusion](https://huggingface.co/valhalla/emoji-diffusion/tree/590d926ba61e02781bfd4935112015d4432f501d) is a Stable Diffusion model for drawing emoji from text. The launcher downloads the weights from Hugging Face on first use.

## Inference

Run from the repository root. The pipeline runs in FP16 on MLU590.

```bash
bash tianyi/platforms/MLU_590/emoji_diffusion/run.sh \
    --prompt 'a smiling sunflower emoji' --seed 42 --output /outputs/emoji_diffusion/sample.png
```

## GenEval

The [settings](../../../models/emoji_diffusion/config.json) match the A100 benchmark at 512 × 512 with 50 PNDM steps, guidance 7.5 and seeds 42–141. GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.65625** on MLU590 and **0.67500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model emoji_diffusion
```
