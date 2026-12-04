# Linum-v2 720p

The recorded run used one A100 to generate 1280 × 720 videos at 24 fps, with 49 frames, 50 denoising steps, CFG 7, and APG rescale 20. The CUDA 12.4 image offloads the DiT and text encoder before VAE decoding. [Author source](https://github.com/Linum-AI/linum-v2/tree/298b1bb9186b5b9ff60331ee44de746734a79075) · [Checkpoint](https://huggingface.co/Linum-AI/linum-v2-720p/tree/e125ae2bec02b352d1c55b265a8a34d5b6ca1eac) · [Sampling configuration](config.json)

```bash
bash tianyi/models/linum_v2_720p/run.sh --prompt 'a person swimming in ocean' --seed 42
python3 evaluation/vbench_t2v/evaluate.py --model linum_v2_720p
```

The recorded VBench score is **0.585393**, the macro mean of 16 dimensions on the frozen 15 clips.
