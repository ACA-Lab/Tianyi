# Lametta

The archived A100 evaluation generated 512 × 512 images with 50 DDIM steps, guidance scale 7.5 and a seeded CPU generator. The UNet and text encoder ran in FP16, with FP16 VAE decoding. [Checkpoint](https://huggingface.co/Lasorco/lametta/tree/a4b6f8b45a731f488eb22180a8b60326a1794a2c) · [Pipeline configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>) · [Sampling settings](config.json)

```bash
bash tianyi/models/lametta/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lametta.png
python3 evaluation/geneval/evaluate.py --model lametta
```

The archived GenEval100 score is **0.74375**.
