# Yayoi Mix

The archived A100 evaluation generated 512 × 512 images with 50 PNDM steps, guidance scale 7.5 and a seeded CPU generator. The UNet and text encoder ran in FP16, with FP32 VAE decoding. [Checkpoint](https://huggingface.co/Kotajiro/yayoi_mix/tree/c010d2719c1356172601da27356895619a7d18f9) · [Pipeline configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>) · [Sampling settings](config.json)

```bash
bash tianyi/models/yayoi_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/yayoi_mix.png
python3 evaluation/geneval/evaluate.py --model yayoi_mix
```

The archived GenEval100 score is **0.76875**.
