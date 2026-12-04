# IrisMix v2

The archived A100 evaluation generated 512 × 512 images with 50 DDIM steps, guidance scale 7.5 and a seeded CPU generator. The UNet and text encoder ran in FP16, with FP16 VAE decoding. [Checkpoint](https://huggingface.co/natsusakiyomi/IrisMix/tree/f636b59c76fb9c67ce11a89100c17de569875ff0) · [Pipeline configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>) · [Sampling settings](config.json)

```bash
bash tianyi/models/iris_mix_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/iris_mix_v2.png
python3 evaluation/geneval/evaluate.py --model iris_mix_v2
```

The archived GenEval100 score is **0.71875**.
