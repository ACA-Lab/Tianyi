# Knollingcase v4 on MLU590

[Knollingcase v4](https://huggingface.co/ProGamerGov/knollingcase-embeddings-sd-v2-0/tree/12b0372a2bf03ce4388b5544cc3555b0f974781b) is a textual inversion embedding for overhead flat lays. The launcher downloads the embedding from Hugging Face and [Stable Diffusion 2.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2) from ModelScope.

## Inference

Run from the repository root. Add `kc16` to the prompt to activate the embedding. The text encoder and U-Net run in FP16 and the VAE decodes in FP32.

```bash
bash tianyi/platforms/MLU_590/knollingcase_sd2_embedding/run.sh \
    --prompt 'kc16, an overhead flat lay of fountain pens and ink bottles' --seed 42 --output /outputs/knollingcase_sd2_embedding/sample.png
```

## GenEval

The [settings](../../../models/knollingcase_sd2_embedding/config.json) match the A100 benchmark at 512 × 512 with 50 DDIM steps, guidance 7.5 and seeds 42–141. GenEval uses the original prompts without `kc16`, so the score measures prompt adherence with the base model.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.54375** on MLU590 and **0.55000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model knollingcase_sd2_embedding
```
