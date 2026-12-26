# EasyFluff V11.1 on MLU590

[EasyFluff](https://huggingface.co/zatochu/EasyFluff/tree/44fc3bd8c631119ea6f731e624009c62a7f1f99e) is a Stable Diffusion checkpoint for illustrated animal characters. It uses v-prediction. The MLU590 runner reads the [A100 settings](../../../models/easyfluff_v11_1/config.json) and generates 512 × 512 images with 50 DPM-Solver++ steps and guidance 7.5. The text encoder and U-Net run in FP16 and the VAE decodes in FP32.

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the checkpoint and [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) from Hugging Face.

```sh
MLU_CARD=0 tianyi/platforms/MLU_590/easyfluff_v11_1/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/easyfluff.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with CPU-seeded noise. The detector runs on CPU. The final score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model easyfluff_v11_1
```

Images and scores go to `outputs/easyfluff_v11_1/geneval100-mlu590/`.
