# HimawariMix v8

The archived A100 evaluation generated 512 × 512 images with 50 PNDM steps, guidance scale 7.5 and a seeded CPU generator. The UNet and text encoder ran in FP16, with FP16 VAE decoding. [Checkpoint](https://huggingface.co/natsusakiyomi/HimawariMixs/tree/e722375733804072dd6c2cc77cd4cdf12faa3292) · [Pipeline configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>) · [Sampling settings](config.json)

```bash
bash tianyi/models/himawari_mix_v8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/himawari_mix_v8.png
python3 evaluation/geneval/evaluate.py --model himawari_mix_v8
```

The archived GenEval100 score is **0.7375**.
