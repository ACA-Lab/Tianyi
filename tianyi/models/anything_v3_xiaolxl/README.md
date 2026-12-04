# Anything V3.0 collection checkpoint

The archived A100 evaluation used `Anything-V3.0.ckpt` at 512 × 512 with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The text encoder and U-Net use FP16, with FP32 decoding through the checkpoint’s embedded VAE. The launcher downloads the pinned checkpoint and SD 1.5 configuration from Hugging Face. [Checkpoint](https://huggingface.co/xiaolxl/Stable-diffusion-models/blob/04b1404d4c2c891bc9941746a13fb8ac4e19dbbc/Anything-V3.0.ckpt)

```bash
GPU_ID=0 tianyi/models/anything_v3_xiaolxl/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/sample.png
```

```bash
python3 evaluation/geneval/evaluate.py --model anything_v3_xiaolxl
```

The archived run passed 76 of 80 single-object prompts and 10 of 20 two-object prompts, yielding a category mean of **0.725**. [GenEval protocol](../../../evaluation/geneval/README.md)
