# Uncanny Valley on MLU590

[Uncanny Valley](https://huggingface.co/deadman44/Miscellaneous_test_models/tree/65ee447716859833f7d8c6d67298b7a03700953f) is a Stable Diffusion 1.5 text-to-image checkpoint. The launcher downloads the checkpoint, SD 1.5 YAML and CLIP files from Hugging Face using the [same revisions as A100](../../../models/uncanny_valley/config.json).

## Inference

```sh
bash tianyi/platforms/MLU_590/uncanny_valley/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/uncanny_valley/bench.png
```

The model generates a 512 × 512 image in 50 DDIM steps with guidance 7.5. The text encoder and UNet run in FP16 on MLU590. The VAE decodes in FP32 on the same card.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model uncanny_valley
```

The command generates one image per prompt on MLU590 with seeds 42–141 and runs GenEval on the CPU. The mean accuracy across the two categories was 0.68750 on MLU590 and 0.71875 on A100.
