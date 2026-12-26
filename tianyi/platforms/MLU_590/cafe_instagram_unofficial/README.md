# Cafe Instagram Unofficial on MLU590

This Stable Diffusion fine-tune produces anime-style illustrations. The MLU runner loads the merged checkpoint in FP16 with the Stable Diffusion 1.5 configuration. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Checkpoint](https://huggingface.co/NoCrypt/cafe-instagram-unofficial/blob/4454119a6414324eb84841e9ea7257c298c286e6/cafe-instagram-unofficial-test-epoch-9-140k-images-fp32.ckpt) · [Base configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/cafe_instagram_unofficial/sample.png`.

```sh
bash tianyi/platforms/MLU_590/cafe_instagram_unofficial/run.sh \
  --prompt 'an illustration of a café terrace under flowering trees' --seed 42 --output /outputs/cafe_instagram_unofficial/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.59375**, with 75/80 and 5/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cafe_instagram_unofficial
```

Images, detector results and `geneval_metrics.json` go to `outputs/cafe_instagram_unofficial/geneval100-mlu590/`.
