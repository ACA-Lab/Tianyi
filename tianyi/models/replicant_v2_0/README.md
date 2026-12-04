# Replicant v2.0

The archived A100 evaluation generated 512 × 512 images with 50 PNDM steps, guidance scale 7.5 and a seeded CPU generator. The UNet and text encoder ran in FP16, with FP32 VAE decoding. [Checkpoint](https://huggingface.co/gsdf/Replicant-V2.0/tree/b307098c41be34b3bc027b3c867b85da8b76c10a) · [Pipeline configuration](<https://modelscope.cn/models/Manojb/stable-diffusion-2-1-base/files?Revision=0e9833715ef10296540586b6aaa0e399c2e008cb>) · [Sampling settings](config.json)

```bash
bash tianyi/models/replicant_v2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/replicant_v2_0.png
python3 evaluation/geneval/evaluate.py --model replicant_v2_0
```

The archived GenEval100 score is **0.725**.
