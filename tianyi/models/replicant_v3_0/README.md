# Replicant v3.0

Replicant v3.0 is a text-to-image model based on Waifu Diffusion 1.5 beta. The runner encodes text on the CPU in FP16. One A100 runs the FP16 UNet and FP32 VAE decode. The defaults are 512 × 512, 50 PNDM steps, guidance 7.5 and a CPU random generator. [Checkpoint](https://huggingface.co/gsdf/Replicant-V3.0/tree/a4f6ee5df5b1f7b28be333a48c924614ddb52842) · [Pipeline configuration](<https://modelscope.cn/models/Manojb/stable-diffusion-2-1-base/files?Revision=0e9833715ef10296540586b6aaa0e399c2e008cb>) · [Sampling settings](config.json)

```bash
bash tianyi/models/replicant_v3_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/replicant_v3_0.png
python3 evaluation/geneval/evaluate.py --model replicant_v3_0
```

The aligned 100-prompt GenEval run scored **0.75** on A100.
