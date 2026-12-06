# AniMix on MLU590

AniMix is a Stable Diffusion merge for images styled like anime screenshots. The runner loads the merged checkpoint in FP16 using the Stable Diffusion 1.5 configuration. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Checkpoint](https://huggingface.co/OedoSoldier/animix/blob/f6ced700cf89d8f1e61906b6c10089a0985ac9c4/animeScreenshotlikeMix_fp16.safetensors) · [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/animix/sample.png`.

```sh
bash tianyi/platforms/MLU_590/animix/run.sh \
  --prompt 'an anime still of a cyclist riding through a quiet town' --seed 42 --output /outputs/animix/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.76250**, with 74/80 and 12/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model animix
```

Images, detector results and `geneval_metrics.json` go to `outputs/animix/geneval100-mlu590/`.
