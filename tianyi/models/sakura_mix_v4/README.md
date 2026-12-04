# SakuraMix v4

The archived A100 evaluation generated 512 × 512 images with 50 DDIM steps, guidance scale 7.5 and a seeded CPU generator. The UNet and text encoder ran in FP16, with FP16 VAE decoding. [Checkpoint](https://huggingface.co/natsusakiyomi/SakuraMix/tree/bd32c3deffb3a1633fbba81977df8064f1307f5b) · [Pipeline configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>) · [Sampling settings](config.json)

```bash
bash tianyi/models/sakura_mix_v4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sakura_mix_v4.png
python3 evaluation/geneval/evaluate.py --model sakura_mix_v4
```

The archived GenEval100 score is **0.7**.
