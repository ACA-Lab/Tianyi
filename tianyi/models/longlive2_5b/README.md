# LongLive 2.0 5B

The A100 run used the full BF16 generator with the Wan 2.2 text encoder and VAE. It sampled one eight-latent-frame block in four denoising steps and decoded 29 frames at 1280 × 704 and 24 fps. [Generator](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B/tree/8521079b863720a57c1a8d9b19c8d9e6ccb04c0f) · [Wan components](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B/files?Revision=d85a629fe7c710f90851baa4b7a53c1b5c4d7f69) · [Sampling settings](config.json)

```bash
bash tianyi/models/longlive2_5b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/longlive2-5b.mp4
python3 evaluation/vbench_t2v/evaluate.py --model longlive2_5b
```

The archived 15-video VBench score is **0.681615**, the mean of 16 dimensions.
