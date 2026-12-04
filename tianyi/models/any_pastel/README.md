# AnyPastel

The archived A100 evaluation generated 512 × 512 images with 50 DDIM steps, guidance scale 7.5 and a seeded CPU generator. The UNet and text encoder ran in FP16, with FP16 VAE decoding. [Checkpoint](https://huggingface.co/m4gnett/any-pastel/tree/2b99740da406d414a0e778d6f1c2b88b71b684f6) · [Pipeline configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>) · [Sampling settings](config.json)

```bash
bash tianyi/models/any_pastel/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/any_pastel.png
python3 evaluation/geneval/evaluate.py --model any_pastel
```

The archived GenEval100 score is **0.725**.
