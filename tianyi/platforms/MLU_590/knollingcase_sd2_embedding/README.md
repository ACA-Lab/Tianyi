# Knollingcase SD2 embedding on MLU590

Knollingcase v4 is a textual inversion embedding for Stable Diffusion 2.0. Add `kc16` to a prompt to arrange its objects in an overhead flat lay. The shared MLU590 image downloads the embedding from Hugging Face and the FP16 base from ModelScope on first use. The MLU590 runner decodes latents in FP32 and uses the base model's DDIM scheduler. [Embedding](https://huggingface.co/ProGamerGov/knollingcase-embeddings-sd-v2-0/tree/12b0372a2bf03ce4388b5544cc3555b0f974781b) · [Base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2)

## Inference

Run from the repository root. The default output mount writes the 512 × 512 image to `outputs/knollingcase_sd2_embedding/sample.png`.

```sh
bash tianyi/platforms/MLU_590/knollingcase_sd2_embedding/run.sh \
  --prompt 'kc16, an overhead flat lay of fountain pens and ink bottles' \
  --seed 42 --output /outputs/knollingcase_sd2_embedding/sample.png
```

## Evaluation

The evaluation sends the 100 GenEval prompts as published, with 50 denoising steps and guidance 7.5. The archived MLU590 score was **0.54375**, with 71/80 single-object and 4/20 two-object prompts correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model knollingcase_sd2_embedding
```

The generated images and `geneval_metrics.json` are saved under `outputs/knollingcase_sd2_embedding/geneval100-mlu590/`.
