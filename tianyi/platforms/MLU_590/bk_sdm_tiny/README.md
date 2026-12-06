# BK-SDM-Tiny on MLU590

BK-SDM-Tiny is a distilled Stable Diffusion model with a smaller UNet for text-to-image generation. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nota-ai/bk-sdm-tiny/tree/0364108e53b7f7f4d2585e817a0b7a83dc261cfa)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/bk_sdm_tiny/sample.png`.

```sh
bash tianyi/platforms/MLU_590/bk_sdm_tiny/run.sh \
  --prompt 'a photo of a bench under a maple tree' --seed 42 --output /outputs/bk_sdm_tiny/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.54375**, with 67/80 and 5/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model bk_sdm_tiny
```

Images, detector results and `geneval_metrics.json` go to `outputs/bk_sdm_tiny/geneval100-mlu590/`.
