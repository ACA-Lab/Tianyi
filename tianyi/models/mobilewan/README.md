# MobileWan

MobileWan replaces the Wan2.2 TI2V transformer with a pruned ReHyAT checkpoint. The archived text-to-video run used FP16, 30 denoising steps and guidance 7.5. The VAE expands the 16 requested frames to 17 output frames at 512 × 512 and 8 fps.

```bash
bash tianyi/models/mobilewan/run.sh --prompt "A heron standing by a pond" \
    --output /outputs/mobilewan.mp4
python3 -m evaluation.vbench_t2v.evaluate --model mobilewan
```

The frozen 50-prompt VBench run scored **0.534317** across 16 dimensions. The archive used four independent A100 shards, with one GPU per inference process. [Author code](https://github.com/Qualcomm-AI-Research/mobilewan/tree/89b12e5df0d3c53dd7cec488628f49873117b3f7) · [MobileWan weights](https://huggingface.co/Qualcomm-AI-Research/mobilewan/tree/02d2d1249ff4bb59017f99a5ec50a93fc9b7b7b4) · [Wan base](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/7f40289b8635c09abeaa1319a8ee660c30002205)
