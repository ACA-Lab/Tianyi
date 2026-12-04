# Replicant v3.0

The archived A100 evaluation generated 512 × 512 images with 50 PNDM steps, guidance scale 7.5 and a seeded CPU generator. The UNet and text encoder ran in FP16, with FP32 VAE decoding. [Checkpoint](https://huggingface.co/gsdf/Replicant-V3.0/tree/a4f6ee5df5b1f7b28be333a48c924614ddb52842) · [Pipeline configuration](<https://modelscope.cn/models/Manojb/stable-diffusion-2-1-base/files?Revision=0e9833715ef10296540586b6aaa0e399c2e008cb>) · [Sampling settings](config.json)

```bash
bash tianyi/models/replicant_v3_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/replicant_v3_0.png
python3 evaluation/geneval/evaluate.py --model replicant_v3_0
```

The archived GenEval100 score is **0.725**.
