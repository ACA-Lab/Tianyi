# RAVEN 1.3B

The archived one-A100 run used BF16 with the author's four-step consistency sampler, shift 5 and CFG 3. Each clip has 81 frames at 832 × 480 and 16 fps. The upstream code and checkpoint are available under CC BY-NC 4.0. [Author source](https://github.com/YanzuoLu/RAVEN/tree/927255c3c7f52ff4513a456f1cfe68726f68d919) · [Checkpoint](https://huggingface.co/mvp-lab/RAVEN/tree/c565789dc653861a2704ee64b01c63d3d2221341)

```bash
bash tianyi/models/raven/run.sh --prompt 'a person swimming in ocean'
python3 evaluation/vbench_t2v/evaluate.py --model raven
```

The archived VBench score is **0.742928**, the mean of 16 dimensions on the frozen 15-prompt subset.
