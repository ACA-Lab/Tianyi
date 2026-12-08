# Replicant v2.0

Generate an image using the author's 640 × 960 recipe with 25 DPM++ 2M Karras steps and guidance 10. The runner uses FP16 CPU text encoding, an FP16 denoiser, an FP32 VAE and a seeded CPU generator. [Checkpoint and recipe](https://huggingface.co/gsdf/Replicant-V2.0/tree/b307098c41be34b3bc027b3c867b85da8b76c10a) · [Pipeline configuration](<https://modelscope.cn/models/Manojb/stable-diffusion-2-1-base/files?Revision=0e9833715ef10296540586b6aaa0e399c2e008cb>)

```bash
bash tianyi/models/replicant_v2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/replicant_v2_0.png
python3 evaluation/geneval/evaluate.py --model replicant_v2_0
```

The aligned A100 run scored **0.82500** on the 100 fixed GenEval prompts. [GenEval data and evaluation](../../../evaluation/geneval/README.md)
