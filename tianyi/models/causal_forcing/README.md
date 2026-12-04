# Causal Forcing

The A100 run used the author's chunkwise sampler and generator weights with Wan 2.1 1.3B components. It used four denoising steps in BF16 and produced 81 frames at 832 × 480 and 16 fps on one GPU. [Author code](https://github.com/thu-ml/Causal-Forcing/tree/8202903297918bcd12810fc4230a4db7fe065e64) · [Checkpoint](https://huggingface.co/zhuhz22/Causal-Forcing/tree/2f8eb8bb6eeb1238da9d13e5420d342a74d634a6/chunkwise) · [Configuration](config.json)

```bash
bash tianyi/models/causal_forcing/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/causal-forcing.mp4
python3 evaluation/vbench_t2v/evaluate.py --model causal_forcing
```

The archived 15-video VBench score is **0.740837**, the mean of 16 dimensions.
