# Stable Diffusion 2.1 Base on MLU590

[Stable Diffusion 2.1 Base](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/tree/4e63672c03103b6c636b8fb4119ba982469b2955) generates 512 × 512 images from text. The [A100 settings](../../../models/stable_diffusion_2_1_base/config.json) use 20 PNDM steps, guidance 7.5 and eta 0.

## Inference

Run from the repository root in the shared MLU590 image. The 12 files downloaded from Hugging Face match the [ModelScope release](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1-base/files?Revision=e7d7cb159deb9e35d3a5bf401c189d395fccfda2). Initial noise uses the [shared A100 tables](../chronoedit_14b/README.md#inference). PNDM applies its FP32 coefficients one at a time and rounds each intermediate result to FP16.

```sh
bash tianyi/platforms/MLU_590/stable_diffusion_2_1_base/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_2_1_base/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with seeds 42–141. The CPU detector counted 76 of 80 single-object images and 7 of 20 two-object images as correct on each platform. Both scores were **0.65**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model stable_diffusion_2_1_base
```
