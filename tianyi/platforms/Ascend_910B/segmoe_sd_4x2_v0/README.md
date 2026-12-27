# SegMoE SD 4×2 v0 on Ascend 910B

The first run downloads the [four-expert checkpoint](https://huggingface.co/segmind/SegMoE-SD-4x2-v0). Sampling uses 50 DDPM steps at 512 × 512 with FP16 denoising and FP32 VAE decoding.

```bash
tianyi/platforms/Ascend_910B/segmoe_sd_4x2_v0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model segmoe_sd_4x2_v0
```
